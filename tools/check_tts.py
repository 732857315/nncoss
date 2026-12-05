#!/usr/bin/env python3
"""nncoss-tts（Rust）与 PyTorch 参考实现对拍 Qwen3-TTS-12Hz。

参考实现按官方 qwen-tts 源码（Apache-2.0）的结构用 PyTorch 重写：声码器用
torch.nn.functional 的卷积、转置卷积与注意力；talker 与多码本预测器用 transformers 自带的
Qwen3Model（talker 的多模态 RoPE 在三个位置相同时与普通 RoPE 相同，脚本里另外检查）。
不导入官方 qwen-tts 包。

检查四项：
0. 分词：一组含大小写、缩写、网址、数字与中英混排的文本，Rust 与官方加载方式的 token id。
1. 声码器：同一组码，Rust 与参考的波形（分块 300 帧、上下文 25 帧）。
2. talker 与预测器：teacher forcing 下每帧的 logits（Rust 用 f32 与 INT8 两种精度）。
3. 贪心生成：f32 下 Rust 与参考逐帧生成的码。

需要 torch、transformers（4.57）、safetensors 与 numpy；示例：

    python3 tools/check_tts.py --model model/Qwen3-TTS-12Hz-0.6B-CustomVoice
"""

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parent.parent
torch.set_grad_enabled(False)


# ---------------------------------------------------------------- 声码器


class Decoder:
    def __init__(self, directory: Path):
        self.c = json.loads((directory / "config.json").read_text())["decoder_config"]
        weights = load_file(str(directory / "model.safetensors"))
        self.w = {k[len("decoder."):]: v.float() for k, v in weights.items() if k.startswith("decoder.")}

    def codebook(self, name):
        usage = self.w[f"{name}._codebook.cluster_usage"].clamp(min=1e-5)
        return self.w[f"{name}._codebook.embedding_sum"] / usage[:, None]

    @staticmethod
    def causal_conv(x, weight, bias, dilation=1, groups=1):
        kernel = (weight.shape[-1] - 1) * dilation + 1
        return F.conv1d(F.pad(x, (kernel - 1, 0)), weight, bias, dilation=dilation, groups=groups)

    @staticmethod
    def trans_conv(x, weight, bias, stride):
        y = F.conv_transpose1d(x, weight, bias, stride=stride)
        pad = weight.shape[-1] - stride
        return y[..., : y.shape[-1] - pad] if pad > 0 else y

    def snake(self, x, name):
        alpha = self.w[f"{name}.alpha"].exp()[None, :, None]
        beta = self.w[f"{name}.beta"].exp()[None, :, None]
        return x + (1.0 / (beta + 1e-9)) * torch.sin(x * alpha) ** 2

    def transformer(self, x):
        c, w = self.c, self.w
        p = "pre_transformer"
        h = F.linear(x, w[f"{p}.input_proj.weight"], w[f"{p}.input_proj.bias"])
        frames = h.shape[1]
        heads, dim = c["num_attention_heads"], c["head_dim"]
        inv = 1.0 / (c["rope_theta"] ** (torch.arange(0, dim, 2, dtype=torch.int64).float() / dim))
        freqs = torch.arange(frames).float()[:, None] * inv[None, :]
        emb = torch.cat([freqs, freqs], -1)
        cos, sin = emb.cos(), emb.sin()

        def rot(t):
            a, b = t[..., : dim // 2], t[..., dim // 2:]
            return torch.cat([-b, a], -1)

        i = torch.arange(frames)
        allowed = (i[None, :] <= i[:, None]) & (i[None, :] > i[:, None] - c["sliding_window"])
        mask = torch.zeros(frames, frames).masked_fill(~allowed, float("-inf"))
        eps = c["rms_norm_eps"]

        def norm(t, weight):
            return weight * (t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + eps))

        for layer in range(c["num_hidden_layers"]):
            q = f"{p}.layers.{layer}"
            n = norm(h, w[f"{q}.input_layernorm.weight"])
            shape = (1, frames, heads, dim)
            qs = F.linear(n, w[f"{q}.self_attn.q_proj.weight"]).view(shape).transpose(1, 2)
            ks = F.linear(n, w[f"{q}.self_attn.k_proj.weight"]).view(shape).transpose(1, 2)
            vs = F.linear(n, w[f"{q}.self_attn.v_proj.weight"]).view(shape).transpose(1, 2)
            qs, ks = qs * cos + rot(qs) * sin, ks * cos + rot(ks) * sin
            scores = qs @ ks.transpose(2, 3) / math.sqrt(dim) + mask
            attended = (scores.softmax(-1) @ vs).transpose(1, 2).reshape(1, frames, heads * dim)
            h = h + w[f"{q}.self_attn_layer_scale.scale"] * F.linear(attended, w[f"{q}.self_attn.o_proj.weight"])
            n = norm(h, w[f"{q}.post_attention_layernorm.weight"])
            gate = F.silu(F.linear(n, w[f"{q}.mlp.gate_proj.weight"])) * F.linear(n, w[f"{q}.mlp.up_proj.weight"])
            h = h + w[f"{q}.mlp_layer_scale.scale"] * F.linear(gate, w[f"{q}.mlp.down_proj.weight"])
        h = norm(h, w[f"{p}.norm.weight"])
        return F.linear(h, w[f"{p}.output_proj.weight"], w[f"{p}.output_proj.bias"])

    def forward(self, codes):  # codes: [frames, 16]
        c, w = self.c, self.w
        codes = torch.as_tensor(codes, dtype=torch.long)
        first = self.codebook("quantizer.rvq_first.vq.layers.0")[codes[:, 0]].T[None]
        q = F.conv1d(first, w["quantizer.rvq_first.output_proj.weight"])
        rest = torch.zeros([1])[0]
        for index in range(c["num_quantizers"] - 1):
            rest = rest + self.codebook(f"quantizer.rvq_rest.vq.layers.{index}")[codes[:, index + 1]].T[None]
        q = q + F.conv1d(rest, w["quantizer.rvq_rest.output_proj.weight"])
        h = self.causal_conv(q, w["pre_conv.conv.weight"], w["pre_conv.conv.bias"])
        h = self.transformer(h.transpose(1, 2)).permute(0, 2, 1)
        for index, factor in enumerate(c["upsampling_ratios"]):
            p = f"upsample.{index}"
            h = self.trans_conv(h, w[f"{p}.0.conv.weight"], w[f"{p}.0.conv.bias"], factor)
            x = h
            h = self.causal_conv(h, w[f"{p}.1.dwconv.conv.weight"], w[f"{p}.1.dwconv.conv.bias"], groups=h.shape[1])
            h = h.permute(0, 2, 1)
            h = F.layer_norm(h, (h.shape[-1],), w[f"{p}.1.norm.weight"], w[f"{p}.1.norm.bias"], eps=1e-6)
            h = F.linear(h, w[f"{p}.1.pwconv1.weight"], w[f"{p}.1.pwconv1.bias"])
            h = F.gelu(h)
            h = F.linear(h, w[f"{p}.1.pwconv2.weight"], w[f"{p}.1.pwconv2.bias"])
            h = x + (w[f"{p}.1.gamma"] * h).permute(0, 2, 1)
        h = self.causal_conv(h, w["decoder.0.conv.weight"], w["decoder.0.conv.bias"])
        for index, rate in enumerate(c["upsample_rates"]):
            p = f"decoder.{index + 1}.block"
            h = self.snake(h, f"{p}.0")
            h = self.trans_conv(h, w[f"{p}.1.conv.weight"], w[f"{p}.1.conv.bias"], rate)
            for unit, dilation in enumerate((1, 3, 9)):
                u = f"{p}.{unit + 2}"
                y = self.snake(h, f"{u}.act1")
                y = self.causal_conv(y, w[f"{u}.conv1.conv.weight"], w[f"{u}.conv1.conv.bias"], dilation)
                y = self.snake(y, f"{u}.act2")
                y = self.causal_conv(y, w[f"{u}.conv2.conv.weight"], w[f"{u}.conv2.conv.bias"])
                h = h + y
        tail = len(c["upsample_rates"]) + 1
        h = self.snake(h, f"decoder.{tail}")
        h = self.causal_conv(h, w[f"decoder.{tail + 1}.conv.weight"], w[f"decoder.{tail + 1}.conv.bias"])
        return h.clamp(-1, 1)[0, 0]

    def decode(self, codes, chunk=300, context=25):
        upsample = int(np.prod(self.c["upsample_rates"] + self.c["upsampling_ratios"]))
        out, start = [], 0
        while start < len(codes):
            end = min(start + chunk, len(codes))
            ctx = context if start - context > 0 else start
            out.append(self.forward(codes[start - ctx:end])[ctx * upsample:])
            start = end
        return torch.cat(out).numpy()


# ---------------------------------------------------------------- talker


def mrope_matches_plain_rope(talker_config):
    """talker 的交错多模态 RoPE（官方 apply_interleaved_rope）在三个位置相同时等于普通 RoPE。"""
    dim = talker_config["head_dim"]
    section = talker_config["rope_scaling"]["mrope_section"]
    inv = 1.0 / (talker_config["rope_theta"] ** (torch.arange(0, dim, 2, dtype=torch.int64).float() / dim))
    positions = torch.arange(50).float()
    freqs = positions[None, :, None] * inv[None, None, :]  # 三个位置相同
    freqs = freqs.expand(3, -1, -1)
    x_t = freqs[0].clone()
    for i, n in enumerate(section[1:], 1):
        x_t[..., i:n * 3:3] = freqs[i, ..., i:n * 3:3]
    return torch.equal(x_t, freqs[0])


class Talker:
    def __init__(self, directory: Path):
        from transformers import AutoTokenizer, Qwen3Config, Qwen3Model

        root = json.loads((directory / "config.json").read_text())
        self.root, self.c = root, root["talker_config"]
        assert mrope_matches_plain_rope(self.c), "多模态 RoPE 与普通 RoPE 不等价"
        weights = load_file(str(directory / "model.safetensors"))
        self.text_embedding = weights.pop("talker.model.text_embedding.weight")  # bf16，按行取用
        w = {k: v.float() for k, v in weights.items()}
        self.w = w

        def build(shape, prefix, vocab):
            config = Qwen3Config(
                vocab_size=vocab,
                hidden_size=shape["hidden_size"],
                intermediate_size=shape["intermediate_size"],
                num_hidden_layers=shape["num_hidden_layers"],
                num_attention_heads=shape["num_attention_heads"],
                num_key_value_heads=shape["num_key_value_heads"],
                head_dim=shape["head_dim"],
                rms_norm_eps=shape["rms_norm_eps"],
                rope_theta=shape["rope_theta"],
                max_position_embeddings=32768,
                attention_bias=False,
                tie_word_embeddings=False,
                attn_implementation="eager",
            )
            model = Qwen3Model(config).float().eval()
            state = {k[len(prefix) + 1:]: v for k, v in w.items() if k.startswith(prefix + ".")}
            state = {k: v for k, v in state.items() if k.startswith(("layers.", "norm."))}
            state["embed_tokens.weight"] = torch.zeros(vocab, shape["hidden_size"])
            missing = model.load_state_dict(state, strict=True)
            assert not missing.missing_keys and not missing.unexpected_keys
            return model

        self.talker = build(self.c, "talker.model", self.c["vocab_size"])
        self.predictor = build(self.c["code_predictor_config"], "talker.code_predictor.model", 2048)
        self.codec = w["talker.model.codec_embedding.weight"]
        self.head = w["talker.codec_head.weight"]
        self.cp_emb = [w[f"talker.code_predictor.model.codec_embedding.{i}.weight"] for i in range(15)]
        self.cp_head = [w[f"talker.code_predictor.lm_head.{i}.weight"] for i in range(15)]
        # 与官方 Qwen3TTSModel.from_pretrained 相同（transformers 4.57.3 下会换掉预分词正则）。
        self.tokenizer = AutoTokenizer.from_pretrained(str(directory), fix_mistral_regex=True)

    def project(self, ids):
        w = self.w
        x = self.text_embedding[torch.as_tensor(ids)].float()
        x = F.silu(F.linear(x, w["talker.text_projection.linear_fc1.weight"], w["talker.text_projection.linear_fc1.bias"]))
        return F.linear(x, w["talker.text_projection.linear_fc2.weight"], w["talker.text_projection.linear_fc2.bias"])

    def prompt(self, text, speaker, language):
        """官方 generate（CustomVoice、非流式文本输入）构造的 talker 输入。"""
        c, root = self.c, self.root
        ids = self.tokenizer(f"<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n")["input_ids"]
        bos, eos, pad = self.project([root["tts_bos_token_id"], root["tts_eos_token_id"], root["tts_pad_token_id"]])
        language_id = None if language == "auto" else c["codec_language_id"][language]
        dialect = c["spk_is_dialect"].get(speaker)
        if language in ("chinese", "auto") and dialect:
            language_id = c["codec_language_id"][dialect]
        if language_id is None:
            prefix = [c["codec_nothink_id"], c["codec_think_bos_id"], c["codec_think_eos_id"]]
        else:
            prefix = [c["codec_think_id"], c["codec_think_bos_id"], language_id, c["codec_think_eos_id"]]
        codes = prefix + [c["spk_id"][speaker], c["codec_pad_id"], c["codec_bos_id"]]
        codec = self.codec[torch.as_tensor(codes)]
        rows = [self.project(ids[:3])]
        text_side = torch.cat([pad[None].expand(len(codes) - 2, -1), bos[None]])
        rows.append(text_side + codec[:-1])
        body = torch.cat([self.project(ids[3:-5]), eos[None]])
        rows.append(body + self.codec[c["codec_pad_id"]])
        rows.append((pad + self.codec[c["codec_bos_id"]])[None])
        return torch.cat(rows), pad, ids

    def predictor_logits(self, hidden, frame):
        """teacher forcing：以真实的前序码为输入，返回 15 个码本的 logits。"""
        inputs = [hidden, self.codec[frame[0]]]
        out = []
        for g in range(15):
            if g > 0:
                inputs.append(self.cp_emb[g - 1][frame[g]])
            h = self.predictor(inputs_embeds=torch.stack(inputs)[None]).last_hidden_state[0, -1]
            out.append(F.linear(h, self.cp_head[g]))
        return out

    def frame_embedding(self, frame, pad):
        e = self.codec[frame[0]].clone()
        for g in range(1, 16):
            e = e + self.cp_emb[g - 1][frame[g]]
        return e + pad

    def teacher(self, text, speaker, language, frames):
        prompt, pad, _ = self.prompt(text, speaker, language)
        inputs = [prompt] + [self.frame_embedding(f, pad)[None] for f in frames[:-1]]
        states = self.talker(inputs_embeds=torch.cat(inputs)[None]).last_hidden_state[0]
        out = []
        for index, frame in enumerate(frames):
            h = states[len(prompt) - 1 + index]
            out.append(torch.cat([F.linear(h, self.head)] + self.predictor_logits(h, frame)))
        return torch.stack(out).numpy(), len(prompt)

    def greedy(self, text, speaker, language, max_frames, penalty=1.05):
        prompt, pad, _ = self.prompt(text, speaker, language)
        out = self.talker(inputs_embeds=prompt[None], use_cache=True)
        cache, h = out.past_key_values, out.last_hidden_state[0, -1]
        history, frames = [], []
        while len(history) < max_frames:
            logits = F.linear(h, self.head).clone()
            for code in set(history):
                logits[code] = logits[code] * penalty if logits[code] < 0 else logits[code] / penalty
            logits[2048:] = float("-inf")
            if len(history) >= 2:
                logits[self.c["codec_eos_token_id"]] = F.linear(h, self.head)[self.c["codec_eos_token_id"]]
            first = int(logits.argmax())
            if first == self.c["codec_eos_token_id"]:
                break
            history.append(first)
            frame = [first]
            inputs = [h, self.codec[first]]
            for g in range(15):
                if g > 0:
                    inputs.append(self.cp_emb[g - 1][frame[g]])
                hp = self.predictor(inputs_embeds=torch.stack(inputs)[None]).last_hidden_state[0, -1]
                frame.append(int(F.linear(hp, self.cp_head[g]).argmax()))
            frames.append(frame)
            out = self.talker(inputs_embeds=self.frame_embedding(frame, pad)[None, None], past_key_values=cache, use_cache=True)
            cache, h = out.past_key_values, out.last_hidden_state[0, -1]
        return frames


# ---------------------------------------------------------------- 对拍


def probe(*args):
    binary = ROOT / "target/release/examples/tts_probe"
    result = subprocess.run([str(binary), *map(str, args)], capture_output=True, text=True)
    if result.returncode != 0:
        sys.exit(f"tts_probe 失败：{result.stderr}")
    return result.stderr.strip()


def probe_stdout(*args):
    binary = ROOT / "target/release/examples/tts_probe"
    result = subprocess.run([str(binary), *map(str, args)], capture_output=True, text=True)
    if result.returncode != 0:
        sys.exit(f"tts_probe 失败：{result.stderr}")
    return result.stdout


def read_codes(path):
    return [list(map(int, line.split())) for line in Path(path).read_text().splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=str(ROOT / "model/Qwen3-TTS-12Hz-0.6B-CustomVoice"))
    parser.add_argument("--text", default="你好，欢迎使用吻灵枢，这是一个用 Rust 实现的语音合成测试。")
    parser.add_argument("--speaker", default="vivian")
    parser.add_argument("--language", default="auto")
    parser.add_argument("--frames", type=int, default=40, help="贪心生成对拍的帧数上限")
    parser.add_argument("--skip-build", action="store_true")
    args = parser.parse_args()
    model = Path(args.model)
    if not args.skip_build:
        subprocess.run(["cargo", "build", "--release", "-p", "nncoss-tts", "--example", "tts_probe"], cwd=ROOT, check=True)
    work = ROOT / "tmp" / "check_tts"
    work.mkdir(parents=True, exist_ok=True)
    failures = []

    # 0. 分词。
    talker = Talker(model)
    samples = [
        "你好，欢迎使用吻灵枢。",
        "I'm testing CamelCase words like nncossTTS and OpenAI's API.",
        "Visit https://example.com/path?a=1 or call 400-123-4567, ok?\tTabs  and   spaces",
        "价格是 3.14 元／斤，HTTP/2 与 WebAssembly（WASM）混排。",
        "DON'T SHOUT; we'll see — naïve café ﬁ",
    ]
    rust_tokens = probe_stdout("tokens", "--model", model, "--text", "\n".join(samples)).splitlines()
    for text, line in zip(samples, rust_tokens):
        expected_ids = talker.tokenizer(text)["input_ids"]
        if list(map(int, line.split())) != expected_ids:
            failures.append(f"分词不一致：{text}")
    print(f"分词：{len(samples)} 段文本，{'一致' if not failures else '不一致'}")

    # 1. 贪心生成（f32）：得到一组码，并与参考逐帧比较。
    codes_path = work / "greedy.codes"
    print(probe("synth", "--model", model, "--text", args.text, "--speaker", args.speaker,
                "--language", args.language, "--precision", "f32", "--greedy", "--frames", args.frames,
                "--out", work / "greedy.wav", "--codes", codes_path))
    rust_frames = read_codes(codes_path)
    reference_frames = talker.greedy(args.text, args.speaker, args.language, args.frames)
    same = 0
    for a, b in zip(rust_frames, reference_frames):
        if a != b:
            break
        same += 1
    print(f"贪心生成：Rust {len(rust_frames)} 帧，参考 {len(reference_frames)} 帧，前 {same} 帧完全相同")
    if same < min(len(rust_frames), len(reference_frames), 10):
        failures.append("贪心生成的前 10 帧不一致")

    # 2. teacher forcing 的 logits（f32 与 INT8）。
    expected, prompt_length = talker.teacher(args.text, args.speaker, args.language, rust_frames)
    print(f"提示长度 {prompt_length}")
    for precision, limit in (("f32", 2e-3), ("int8", None)):
        out = work / f"teacher-{precision}.f32"
        probe("teacher", "--model", model, "--text", args.text, "--speaker", args.speaker,
              "--language", args.language, "--precision", precision, "--codes", codes_path, "--out", out)
        actual = np.fromfile(out, dtype="<f4").reshape(expected.shape[0], -1)
        if actual.shape != expected.shape:
            failures.append(f"{precision} logits 形状 {actual.shape} != {expected.shape}")
            continue
        vocab = talker.c["vocab_size"]
        t_err = np.abs(actual[:, :vocab] - expected[:, :vocab]).max()
        p_err = np.abs(actual[:, vocab:] - expected[:, vocab:]).max()
        scale = np.abs(expected).max()
        t_top = (actual[:, :2048].argmax(1) == expected[:, :2048].argmax(1)).mean()
        groups = actual[:, vocab:].reshape(len(actual), 15, -1)
        groups_ref = expected[:, vocab:].reshape(len(actual), 15, -1)
        p_top = (groups.argmax(2) == groups_ref.argmax(2)).mean()
        print(f"{precision}：talker logits 最大误差 {t_err:.2e}，预测器 {p_err:.2e}（logits 量级 {scale:.1f}）；"
              f"top-1 一致率 talker {t_top:.1%}，预测器 {p_top:.1%}")
        if limit is not None and max(t_err, p_err) > limit * scale:
            failures.append(f"{precision} logits 误差过大")
        if limit is None and (t_top < 0.9 or p_top < 0.8):
            failures.append("INT8 的 top-1 一致率过低")

    # 3. 声码器。
    decoder = Decoder(model / "speech_tokenizer")
    wave_path = work / "decode.f32"
    print(probe("decode", "--model", model, "--codes", codes_path, "--out", wave_path))
    actual = np.fromfile(wave_path, dtype="<f4")
    expected = decoder.decode(rust_frames)
    if actual.shape != expected.shape:
        failures.append(f"波形长度 {actual.shape} != {expected.shape}")
    else:
        error = np.abs(actual - expected).max()
        snr = 10 * np.log10((expected ** 2).sum() / max(((actual - expected) ** 2).sum(), 1e-30))
        print(f"声码器：{len(actual)} 个采样点，最大误差 {error:.2e}，信噪比 {snr:.1f} dB")
        if error > 1e-3:
            failures.append("声码器波形误差过大")

    if failures:
        print("失败：" + "；".join(failures))
        sys.exit(1)
    print("全部通过")


if __name__ == "__main__":
    main()
