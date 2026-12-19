import argparse
import copy
import hashlib
import json
import math
import platform
import struct
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wasm import (
    ABS_TOLERANCE,
    GOLDEN_DIR,
    REL_TOLERANCE,
    ROOT,
    GoldenMismatch,
    NativeTarget,
    WasmTarget,
    decode_golden,
    encode_golden,
    load_fixtures,
    native_library_name,
    run_case,
    within_tolerance,
)

MASK = (1 << 64) - 1
PROMPT_LENGTH = 12
GREEDY_LENGTH = 6
LINEAR_GAIN = 1.5
MIN_GREEDY_MARGIN = 0.1
MAX_CACHE_ERROR = 1e-9
REGENERATION_TOLERANCE = 1e-6
HEADER_LENGTH = 64
ROPE_MODE_OFFSET = 52
ROPE_THETA_OFFSET = 60
FAMILIES = {
    "llama": ("LlamaConfig", "LlamaForCausalLM", False, False),
    "qwen2": ("Qwen2Config", "Qwen2ForCausalLM", True, False),
    "qwen3": ("Qwen3Config", "Qwen3ForCausalLM", False, True),
}
CASES = (
    {
        "name": "llama_gqa_untied",
        "family": "llama",
        "prompt_seed": 5,
        "config": {
            "vocab_size": 29, "hidden_size": 16, "intermediate_size": 40, "num_hidden_layers": 2,
            "num_attention_heads": 4, "num_key_value_heads": 2, "max_position_embeddings": 32,
            "rms_norm_eps": 1e-5, "rope_theta": 10000.0, "tie_word_embeddings": False,
        },
    },
    {
        "name": "llama_mha_tied",
        "family": "llama",
        "prompt_seed": 2,
        "config": {
            "vocab_size": 23, "hidden_size": 16, "intermediate_size": 24, "num_hidden_layers": 3,
            "num_attention_heads": 2, "num_key_value_heads": 2, "max_position_embeddings": 48,
            "rms_norm_eps": 1e-6, "rope_theta": 500000.0, "tie_word_embeddings": True,
        },
    },
    {
        "name": "qwen2_gqa_tied",
        "family": "qwen2",
        "prompt_seed": 6,
        "config": {
            "vocab_size": 31, "hidden_size": 24, "intermediate_size": 24, "num_hidden_layers": 2,
            "num_attention_heads": 6, "num_key_value_heads": 2, "max_position_embeddings": 32,
            "rms_norm_eps": 1e-6, "rope_theta": 1000000.0, "tie_word_embeddings": True,
        },
    },
    {
        "name": "qwen2_mqa_untied",
        "family": "qwen2",
        "prompt_seed": 0,
        "config": {
            "vocab_size": 19, "hidden_size": 16, "intermediate_size": 24, "num_hidden_layers": 1,
            "num_attention_heads": 2, "num_key_value_heads": 1, "max_position_embeddings": 24,
            "rms_norm_eps": 1e-5, "rope_theta": 10000.0, "tie_word_embeddings": False,
        },
    },
    {
        "name": "qwen3_gqa_tied",
        "family": "qwen3",
        "prompt_seed": 5,
        "config": {
            "vocab_size": 27, "hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 2,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8, "max_position_embeddings": 32,
            "rms_norm_eps": 1e-6, "rope_theta": 1000000.0, "tie_word_embeddings": True,
        },
    },
    {
        "name": "qwen3_narrow_untied",
        "family": "qwen3",
        "prompt_seed": 4,
        "config": {
            "vocab_size": 17, "hidden_size": 24, "intermediate_size": 16, "num_hidden_layers": 1,
            "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 6, "max_position_embeddings": 24,
            "rms_norm_eps": 1e-5, "rope_theta": 10000.0, "tie_word_embeddings": False,
        },
    },
)


class SplitMix64:
    def __init__(self, seed):
        self.state = seed & MASK

    def next(self):
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK
        value = self.state
        value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & MASK
        return value ^ (value >> 31)

    def unit(self):
        return ((self.next() >> 40) - (1 << 23)) / (1 << 23)


def stream(case_name, label):
    digest = hashlib.sha256(f"{case_name}:{label}".encode("utf-8")).digest()
    return SplitMix64(int.from_bytes(digest[:8], "little"))


def parameter_values(case_name, name, shape):
    generator = stream(case_name, name)
    count = math.prod(shape)
    if name.endswith(".bias"):
        return [0.5 * generator.unit() for _ in range(count)]
    if len(shape) == 1:
        return [1.0 + 0.5 * generator.unit() for _ in range(count)]
    if name.endswith("embed_tokens.weight"):
        return [generator.unit() for _ in range(count)]
    scale = LINEAR_GAIN * math.sqrt(3.0 / shape[1])
    return [scale * generator.unit() for _ in range(count)]


def prompt_tokens(case_name, seed, vocab):
    generator = stream(case_name, f"prompt:{seed}")
    tokens = [generator.next() % vocab for _ in range(PROMPT_LENGTH)]
    tokens[7] = tokens[2]
    return tokens


def require_dependencies():
    try:
        import safetensors
        import safetensors.torch
        import torch
        import transformers
    except ImportError as error:
        raise SystemExit(
            "黄金数据生成依赖 torch、transformers 与 safetensors；"
            "请在仓库外的临时环境安装 tools/golden_requirements.txt 后运行"
        ) from error
    torch.set_num_threads(1)
    versions = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "safetensors": safetensors.__version__,
    }
    return torch, transformers, safetensors.torch, versions


def family_classes(family, transformers):
    config_name, model_name, _, _ = FAMILIES[family]
    return getattr(transformers, config_name), getattr(transformers, model_name)


def save_checkpoint(case_name, family, config, directory, torch, transformers):
    config_class, model_class = family_classes(family, transformers)
    model = model_class(config_class(**config)).eval()
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            values = parameter_values(case_name, name, tuple(parameter.shape))
            parameter.copy_(torch.tensor(values, dtype=torch.float32).reshape(parameter.shape))
    model.save_pretrained(directory, safe_serialization=True)


def tensor_plan(config, has_qkv_bias, has_qk_norm):
    vocab, hidden, intermediate = int(config["vocab_size"]), int(config["hidden_size"]), int(config["intermediate_size"])
    heads = int(config["num_attention_heads"])
    kv_heads = int(config.get("num_key_value_heads") or heads)
    head_dim = int(config.get("head_dim") or (hidden // heads))
    q_dim, kv_dim = heads * head_dim, kv_heads * head_dim
    plan = [("model.embed_tokens.weight", (vocab, hidden))]
    for layer in range(int(config["num_hidden_layers"])):
        prefix = f"model.layers.{layer}"
        plan.extend((
            (f"{prefix}.input_layernorm.weight", (hidden,)),
            (f"{prefix}.self_attn.q_proj.weight", (q_dim, hidden)),
            (f"{prefix}.self_attn.k_proj.weight", (kv_dim, hidden)),
            (f"{prefix}.self_attn.v_proj.weight", (kv_dim, hidden)),
        ))
        if has_qkv_bias:
            plan.extend((
                (f"{prefix}.self_attn.q_proj.bias", (q_dim,)),
                (f"{prefix}.self_attn.k_proj.bias", (kv_dim,)),
                (f"{prefix}.self_attn.v_proj.bias", (kv_dim,)),
            ))
        if has_qk_norm:
            plan.extend((
                (f"{prefix}.self_attn.q_norm.weight", (head_dim,)),
                (f"{prefix}.self_attn.k_norm.weight", (head_dim,)),
            ))
        plan.extend((
            (f"{prefix}.self_attn.o_proj.weight", (hidden, q_dim)),
            (f"{prefix}.post_attention_layernorm.weight", (hidden,)),
            (f"{prefix}.mlp.gate_proj.weight", (intermediate, hidden)),
            (f"{prefix}.mlp.up_proj.weight", (intermediate, hidden)),
            (f"{prefix}.mlp.down_proj.weight", (hidden, intermediate)),
        ))
    plan.append(("model.norm.weight", (hidden,)))
    if not bool(config.get("tie_word_embeddings", False)):
        plan.append(("lm_head.weight", (vocab, hidden)))
    return plan


def serialize_f32_fixture(checkpoint, family, torch, safetensors_torch):
    config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    _, _, has_qkv_bias, has_qk_norm = FAMILIES[family]
    plan = tensor_plan(config, has_qkv_bias, has_qk_norm)
    tensors = safetensors_torch.load_file(str(checkpoint / "model.safetensors"))
    heads = int(config["num_attention_heads"])
    kv_heads = int(config.get("num_key_value_heads") or heads)
    head_dim = int(config.get("head_dim") or (int(config["hidden_size"]) // heads))
    tied = bool(config.get("tie_word_embeddings", False))
    flags = int(tied) | (int(has_qkv_bias) << 1) | (int(has_qk_norm) << 2)
    chunks = [
        b"NNCSLLM\0",
        struct.pack(
            "<12I",
            1,
            1,
            int(config["vocab_size"]),
            int(config["hidden_size"]),
            int(config["intermediate_size"]),
            int(config["num_hidden_layers"]),
            heads,
            kv_heads,
            head_dim,
            int(config["max_position_embeddings"]),
            flags,
            0,
        ),
        struct.pack("<2f", float(config["rms_norm_eps"]), float(config["rope_theta"])),
    ]
    for name, shape in plan:
        tensor = tensors[name].detach().to(dtype=torch.float32).cpu().contiguous()
        if tuple(tensor.shape) != tuple(shape):
            raise ValueError(f"权重 {name} 形状为 {list(tensor.shape)}，预期为 {list(shape)}")
        array = tensor.numpy()
        if sys.byteorder != "little":
            array = array.byteswap()
        chunks.append(array.tobytes())
    return b"".join(chunks), plan


def reference(model, prompt, torch):
    double = copy.deepcopy(model).double()
    margin = math.inf
    greedy = []
    with torch.no_grad():
        output = double(input_ids=torch.tensor([prompt]), use_cache=True)
        cached = [output.logits[0]]
        for _ in range(GREEDY_LENGTH):
            top = torch.topk(cached[-1][-1], 2)
            margin = min(margin, float(top.values[0] - top.values[1]))
            greedy.append(int(top.indices[0]))
            output = double(
                input_ids=torch.tensor([[greedy[-1]]]),
                past_key_values=output.past_key_values,
                use_cache=True,
            )
            cached.append(output.logits[0])
        tokens = torch.tensor([prompt + greedy])
        full = double(input_ids=tokens, use_cache=False).logits[0]
        single = model(input_ids=tokens, use_cache=False).logits[0]
    return {
        "greedy": greedy,
        "logits": full.to(torch.float32).tolist(),
        "margin": margin,
        "cache_error": float((torch.cat(cached) - full).abs().max()),
        "f32_error": float((single.double() - full).abs().max()),
        "f32_within_tolerance": all(
            within_tolerance(left, right)
            for left, right in zip(single.flatten().tolist(), full.flatten().tolist())
        ),
    }


def build_case(case, workdir, torch, transformers, safetensors_torch):
    name, family, config = case["name"], case["family"], case["config"]
    checkpoint = workdir / name / "checkpoint"
    save_checkpoint(name, family, config, checkpoint, torch, transformers)
    model_bytes, plan = serialize_f32_fixture(checkpoint, family, torch, safetensors_torch)
    _, model_class = family_classes(family, transformers)
    model = model_class.from_pretrained(checkpoint, local_files_only=True).eval()
    prompt = prompt_tokens(name, case["prompt_seed"], config["vocab_size"])
    result = reference(model, prompt, torch)
    if result["margin"] < MIN_GREEDY_MARGIN:
        raise RuntimeError(f"{name} 贪心参考的 top-2 间隔 {result['margin']:.3g} 过小，无法作为稳定黄金数据")
    if result["cache_error"] > MAX_CACHE_ERROR:
        raise RuntimeError(f"{name} 的 Hugging Face KV Cache 与无缓存前向相差 {result['cache_error']:.3g}")
    if not result["f32_within_tolerance"]:
        raise RuntimeError(f"{name} 的 Hugging Face f32 前向与 f64 参考相差 {result['f32_error']:.3g}，超出对拍容差")
    golden_bytes = encode_golden(config["vocab_size"], prompt, result["greedy"], result["logits"])
    print(
        f"  {name}: model_bytes={len(model_bytes)} hf_f32_vs_f64={result['f32_error']:.3g} "
        f"hf_cache_vs_full={result['cache_error']:.3g} greedy_margin={result['margin']:.3g}"
    )
    return {
        "name": name,
        "family": family,
        "config": config,
        "plan": plan,
        "model": model_bytes,
        "golden_bytes": golden_bytes,
        "golden": decode_golden(golden_bytes),
    }


def run_live(targets, built):
    for target in targets:
        maximum = max(run_case(target, item["name"], item["model"], item["golden"]) for item in built)
        print(f"  {target.name}: {len(built)} 个用例通过，最大 logits 误差={maximum:.3g}")


def expect_mismatch(target, item, mutated, label):
    try:
        run_case(target, item["name"], bytes(mutated), item["golden"])
    except GoldenMismatch:
        return
    raise RuntimeError(f"{item['name']} 在{label}后仍通过对拍，黄金数据缺乏区分能力")


def run_mutation_controls(target, built):
    tensors = 0
    for item in built:
        model = item["model"]
        mutated = bytearray(model)
        mutated[ROPE_MODE_OFFSET:ROPE_MODE_OFFSET + 4] = struct.pack("<I", 1)
        expect_mismatch(target, item, mutated, "改为 Interleaved RoPE ")
        mutated = bytearray(model)
        theta = struct.unpack_from("<f", model, ROPE_THETA_OFFSET)[0]
        struct.pack_into("<f", mutated, ROPE_THETA_OFFSET, theta * 4.0)
        expect_mismatch(target, item, mutated, "放大 rope_theta ")
        offset = HEADER_LENGTH
        for name, shape in item["plan"]:
            length = 4 * math.prod(shape)
            mutated = bytearray(model)
            for index in range(offset + 3, offset + length, 4):
                mutated[index] ^= 0x80
            expect_mismatch(target, item, mutated, f"对 {name} 取反")
            offset += length
            tensors += 1
        if offset != len(model):
            raise RuntimeError(f"{item['name']} 的导出长度与张量计划不一致")
    print(
        f"  {target.name}: {len(built)} 个用例在改写 RoPE 布局、放大 rope_theta "
        f"或对任一导出张量取反（共 {tensors} 个）后均被黄金数据判为不一致"
    )


def manifest_for(built, versions):
    return {
        "format": 1,
        "generator": {"script": "tools/make_golden_llm.py", **versions},
        "reference": "Hugging Face float64 forward without KV cache, rounded to f32",
        "cases": [
            {
                "name": item["name"],
                "family": item["family"],
                "config": item["config"],
                "prompt_length": len(item["golden"]["prompt"]),
                "greedy_length": len(item["golden"]["greedy"]),
                "model_sha256": hashlib.sha256(item["model"]).hexdigest(),
                "golden_sha256": hashlib.sha256(item["golden_bytes"]).hexdigest(),
            }
            for item in built
        ],
    }


def write_fixtures(built, directory, versions):
    directory.mkdir(parents=True, exist_ok=True)
    expected = {"manifest.json"}
    for item in built:
        expected.update((f"{item['name']}.nncossllm", f"{item['name']}.golden"))
    stale = sorted(path.name for path in directory.iterdir() if path.name not in expected)
    if stale:
        raise RuntimeError(f"夹具目录包含不属于当前用例的文件，请人工确认后移除：{stale}")
    for item in built:
        (directory / f"{item['name']}.nncossllm").write_bytes(item["model"])
        (directory / f"{item['name']}.golden").write_bytes(item["golden_bytes"])
    text = json.dumps(manifest_for(built, versions), ensure_ascii=False, indent=2) + "\n"
    (directory / "manifest.json").write_text(text, encoding="utf-8")
    print(f"  已写入 {len(built)} 个用例到 {directory}")


def compare_committed(built, directory, versions):
    manifest, cases = load_fixtures(directory)
    committed = {name: (model, golden) for name, model, golden in cases}
    names = [item["name"] for item in built]
    if sorted(committed) != sorted(names):
        raise RuntimeError(f"已提交夹具的用例 {sorted(committed)} 与生成脚本的用例 {sorted(names)} 不一致")
    maximum = 0.0
    for item in built:
        model, golden = committed[item["name"]]
        if model != item["model"]:
            raise RuntimeError(f"{item['name']}.nncossllm 与重新导出的模型不是逐字节一致")
        fresh = item["golden"]
        if (golden["vocab"], golden["prompt"], golden["greedy"]) != (fresh["vocab"], fresh["prompt"], fresh["greedy"]):
            raise RuntimeError(f"{item['name']}.golden 的 token 序列与重新生成的结果不一致")
        for row, fresh_row in zip(golden["logits"], fresh["logits"]):
            for left, right in zip(row, fresh_row):
                maximum = max(maximum, abs(left - right))
        if maximum > REGENERATION_TOLERANCE:
            raise RuntimeError(f"{item['name']}.golden 的 logits 与重新生成的结果相差 {maximum:.3g}")
    recorded = manifest["generator"]
    drift = [
        f"{key} {recorded.get(key)} -> {versions[key]}"
        for key in ("torch", "transformers", "safetensors")
        if recorded.get(key) != versions[key]
    ]
    print(f"  已提交夹具可复现：模型逐字节一致，logits 最大差异={maximum:.3g}")
    if drift:
        print(f"  注意：当前依赖版本与夹具记录不同（{'; '.join(drift)}）")


def main():
    parser = argparse.ArgumentParser(description="用本地生成的 tiny Hugging Face 模型生成并校验 PyTorch 黄金数据")
    parser.add_argument("--native", type=Path, default=ROOT / "target" / "release" / native_library_name())
    parser.add_argument("--wasm", type=Path, default=ROOT / "target" / "wasm32-unknown-unknown" / "release" / "nncoss_runtime.wasm")
    parser.add_argument("--fixtures", type=Path, default=GOLDEN_DIR, help="黄金夹具目录")
    parser.add_argument("--write", action="store_true", help="全部对拍通过后覆盖写入夹具，而不是与已提交夹具比较")
    args = parser.parse_args()
    torch, transformers, safetensors_torch, versions = require_dependencies()
    print(f"参考实现：{', '.join(f'{key} {value}' for key, value in versions.items())}")
    print(f"对拍容差：{ABS_TOLERANCE:g} + {REL_TOLERANCE:g}×|参考值|")
    (ROOT / "tmp").mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / "tmp", prefix="nncoss-golden-") as folder:
        workdir = Path(folder)
        print("生成 tiny 模型、导出并计算 Hugging Face 参考：")
        built = [build_case(case, workdir, torch, transformers, safetensors_torch) for case in CASES]
        native = NativeTarget(args.native)
        print("对拍 Rust 后端：")
        run_live((native, WasmTarget(args.wasm)), built)
        print("反向对照：")
        run_mutation_controls(native, built)
    print("夹具：")
    if args.write:
        write_fixtures(built, args.fixtures, versions)
    else:
        compare_committed(built, args.fixtures, versions)
    print("PyTorch／Hugging Face 黄金对拍流程通过")


if __name__ == "__main__":
    main()
