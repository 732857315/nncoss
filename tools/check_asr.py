#!/usr/bin/env python3
"""nncoss-asr（Rust）与 PyTorch 参考实现对拍 Qwen3-ASR。

参考实现不导入官方 qwen-asr 包：
- 特征：transformers 的 WhisperFeatureExtractor（模型目录的 preprocessor_config.json，与官方
  处理器相同的 padding=True、truncation=False）；
- 音频编码器：按官方源码（Apache-2.0）的结构用 torch.nn.functional 重写（分块补零、三层卷积、
  块内位置编码、按窗口分块的注意力）；
- 提示：模型目录的 chat_template.json 渲染，音频占位符展开成编码器输出的个数，以官方的
  fix_mistral_regex=True 方式分词；
- 文本解码器：transformers 自带的 Qwen3Model（多模态 RoPE 在三个轴的位置相同时与普通 RoPE
  相同，脚本里另外检查），输出层与嵌入共享。

每段音频检查：梅尔特征、编码器输出、提示 token、teacher forcing 下每步的 logits（f32 与 INT8），
以及 f32 下 Rust 与参考贪心生成的 token 是否完全相同。Rust 一侧由
target/release/examples/asr_probe 给出；参考由它写出的 16 kHz 采样开始，所以重采样不在对拍范围内。

需要 torch、transformers（4.57）、safetensors 与 numpy；示例：

    python3 tools/check_asr.py --model model/Qwen3-ASR-0.6B --audio a.wav --audio b.mp3
"""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parent.parent
torch.set_grad_enabled(False)


def output_lengths(lengths):
    """官方 _get_feat_extract_output_lengths：每 100 帧 13 个位置，余下的经三次步长 2。"""
    leave = lengths % 100
    feat = (leave - 1) // 2 + 1
    return ((feat - 1) // 2 + 1 - 1) // 2 + 1 + (lengths // 100) * 13


def sinusoids(length, channels, max_timescale=10000):
    increment = np.log(max_timescale) / (channels // 2 - 1)
    inv = torch.exp(-increment * torch.arange(channels // 2).float())
    scaled = torch.arange(length)[:, None] * inv[None, :]
    return torch.cat([torch.sin(scaled), torch.cos(scaled)], dim=1)


class Encoder:
    def __init__(self, weights, config):
        prefix = "thinker.audio_tower."
        self.w = {k[len(prefix):]: v.float() for k, v in weights.items() if k.startswith(prefix)}
        self.c = config
        self.positions = sinusoids(config["max_source_positions"], config["d_model"])

    def forward(self, mel):  # mel: [mels, frames]
        c, w = self.c, self.w
        frames = mel.shape[1]
        chunk = c["n_window"] * 2
        count = math.ceil(frames / chunk)
        lengths = [chunk] * count
        if frames % chunk:
            lengths[-1] = frames % chunk
        pieces = mel.T.split(lengths, dim=0)
        x = torch.nn.utils.rnn.pad_sequence(pieces, batch_first=True).transpose(1, 2)[:, None]
        for name in ("conv2d1", "conv2d2", "conv2d3"):
            x = F.gelu(F.conv2d(x, w[f"{name}.weight"], w[f"{name}.bias"], stride=2, padding=1))
        b, ch, f, t = x.shape
        x = F.linear(x.permute(0, 3, 1, 2).reshape(b, t, ch * f), w["conv_out.weight"])
        x = x + self.positions[:t][None]
        valid = [int(output_lengths(torch.tensor(n))) for n in lengths]
        mask = torch.zeros(b, t, dtype=torch.bool)
        for i, n in enumerate(valid):
            mask[i, :n] = True
        h = x[mask]
        total = h.shape[0]
        assert total == int(output_lengths(torch.tensor(frames)))
        window = t * (c["n_window_infer"] // chunk)
        bounds = [window] * (total // window) + ([total % window] if total % window else [])
        allowed = torch.zeros(total, total, dtype=torch.bool)
        start = 0
        for n in bounds:
            allowed[start:start + n, start:start + n] = True
            start += n
        d, heads = c["d_model"], c["encoder_attention_heads"]
        for i in range(c["encoder_layers"]):
            p = f"layers.{i}."
            y = F.layer_norm(h, (d,), w[p + "self_attn_layer_norm.weight"], w[p + "self_attn_layer_norm.bias"], 1e-5)

            def project(name):
                out = F.linear(y, w[p + f"self_attn.{name}.weight"], w[p + f"self_attn.{name}.bias"])
                return out.reshape(total, heads, -1).transpose(0, 1)

            o = F.scaled_dot_product_attention(project("q_proj"), project("k_proj"), project("v_proj"),
                                               attn_mask=allowed)
            o = o.transpose(0, 1).reshape(total, d)
            h = h + F.linear(o, w[p + "self_attn.out_proj.weight"], w[p + "self_attn.out_proj.bias"])
            y = F.layer_norm(h, (d,), w[p + "final_layer_norm.weight"], w[p + "final_layer_norm.bias"], 1e-5)
            y = F.linear(F.gelu(F.linear(y, w[p + "fc1.weight"], w[p + "fc1.bias"])), w[p + "fc2.weight"], w[p + "fc2.bias"])
            h = h + y
        h = F.layer_norm(h, (d,), w["ln_post.weight"], w["ln_post.bias"], 1e-5)
        h = F.gelu(F.linear(h, w["proj1.weight"], w["proj1.bias"]))
        return F.linear(h, w["proj2.weight"], w["proj2.bias"])


def interleaved_mrope_matches_plain(text_config):
    """官方 apply_interleaved_mrope：三个轴的位置相同时，结果就是普通 RoPE 的频率。"""
    section = text_config["rope_scaling"]["mrope_section"]
    freqs = torch.randn(1, 1, 5, sum(section)).expand(3, 1, 5, -1).clone()
    x = freqs[0].clone()
    for dim, offset in enumerate((1, 2), start=1):
        idx = slice(offset, section[dim] * 3, 3)
        x[..., idx] = freqs[dim, ..., idx]
    return torch.equal(x, freqs[0])


class Reference:
    def __init__(self, directory: Path):
        from transformers import AutoTokenizer, Qwen3Config, Qwen3Model, WhisperFeatureExtractor

        root = json.loads((directory / "config.json").read_text())
        thinker = root["thinker_config"]
        self.thinker = thinker
        text = thinker["text_config"]
        assert interleaved_mrope_matches_plain(text), "多模态 RoPE 与普通 RoPE 不等价"
        weights = load_file(str(directory / "model.safetensors"))
        self.encoder = Encoder(weights, thinker["audio_config"])
        config = Qwen3Config(
            vocab_size=text["vocab_size"],
            hidden_size=text["hidden_size"],
            intermediate_size=text["intermediate_size"],
            num_hidden_layers=text["num_hidden_layers"],
            num_attention_heads=text["num_attention_heads"],
            num_key_value_heads=text["num_key_value_heads"],
            head_dim=text["head_dim"],
            rms_norm_eps=text["rms_norm_eps"],
            rope_theta=text["rope_theta"],
            max_position_embeddings=text["max_position_embeddings"],
            attention_bias=text["attention_bias"],
            tie_word_embeddings=True,
            attn_implementation="eager",
        )
        prefix = "thinker.model."
        state = {k[len(prefix):]: v.float() for k, v in weights.items() if k.startswith(prefix)}
        head = weights.get("thinker.lm_head.weight")
        if head is not None:
            assert torch.equal(head, weights["thinker.model.embed_tokens.weight"]), "lm_head 与嵌入不同"
        del weights
        self.model = Qwen3Model(config).float().eval()
        result = self.model.load_state_dict(state, strict=True, assign=True)
        assert not result.missing_keys and not result.unexpected_keys
        self.embed = self.model.embed_tokens.weight
        self.features = WhisperFeatureExtractor.from_pretrained(str(directory))
        self.tokenizer = AutoTokenizer.from_pretrained(str(directory), fix_mistral_regex=True)
        self.template = json.loads((directory / "chat_template.json").read_text())["chat_template"]
        generation = json.loads((directory / "generation_config.json").read_text())
        eos = generation["eos_token_id"]
        self.eos = set(eos if isinstance(eos, list) else [eos])

    def mel(self, samples):
        out = self.features(samples, sampling_rate=16000, padding=True, truncation=False,
                            return_attention_mask=True, return_tensors="pt")
        frames = int(out["attention_mask"].sum())
        return out["input_features"][0, :, :frames]  # [mels, frames]

    def prompt(self, context, positions, language):
        messages = [
            {"role": "system", "content": context},
            {"role": "user", "content": [{"type": "audio", "audio": ""}]},
        ]
        text = self.tokenizer.apply_chat_template(messages, chat_template=self.template,
                                                  add_generation_prompt=True, tokenize=False)
        if language:
            text += f"language {language}<asr_text>"
        text = text.replace("<|audio_pad|>", "<|audio_pad|>" * positions, 1)
        return self.tokenizer(text)["input_ids"]

    def embeddings(self, ids, audio):
        x = self.embed[torch.as_tensor(ids)].clone()
        slots = torch.as_tensor(ids) == self.thinker["audio_token_id"]
        assert int(slots.sum()) == audio.shape[0]
        x[slots] = audio
        return x

    def teacher(self, inputs, tokens):
        """inputs 之后依次接上 tokens，返回 prefill 之后与每个 token 之后的 logits。"""
        x = torch.cat([inputs, self.embed[torch.as_tensor(tokens, dtype=torch.long)]])
        h = self.model(inputs_embeds=x[None]).last_hidden_state[0]
        return F.linear(h[inputs.shape[0] - 1:], self.embed)

    def greedy(self, inputs, limit):
        out = self.model(inputs_embeds=inputs[None], use_cache=True)
        past, h = out.past_key_values, out.last_hidden_state[0, -1]
        tokens = []
        while len(tokens) < limit:
            token = int(F.linear(h, self.embed).argmax())
            if token in self.eos:
                break
            tokens.append(token)
            out = self.model(inputs_embeds=self.embed[token][None, None], past_key_values=past, use_cache=True)
            past, h = out.past_key_values, out.last_hidden_state[0, -1]
        return tokens


def probe(model, audio, out, precision, args):
    command = [str(ROOT / "target/release/examples/asr_probe"), "--model", str(model), "--audio", str(audio),
               "--out", str(out), "--precision", precision, "--max-tokens", str(args.max_tokens)]
    if args.seconds:
        command += ["--seconds", str(args.seconds)]
    if args.language:
        command += ["--language", args.language]
    if args.context:
        command += ["--context", args.context]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        sys.exit(f"asr_probe 失败：{result.stderr}")
    meta = json.loads((out / "result.json").read_text())
    read = lambda name, cols: np.fromfile(out / name, dtype="<f4").reshape(-1, cols)
    ids = lambda name: [int(v) for v in (out / name).read_text().split()]
    return {
        "meta": meta,
        "samples": np.fromfile(out / "samples.f32", dtype="<f4"),
        "mel": read("mel.f32", meta["mels"]),
        "encoder": read("encoder.f32", meta["hidden"]),
        "logits": read("logits.f32", meta["vocab"]),
        "prompt": ids("prompt.txt"),
        "tokens": ids("tokens.txt"),
    }


def relative(actual, expected):
    actual, expected = np.asarray(actual, dtype=np.float64), np.asarray(expected, dtype=np.float64)
    return float(np.abs(actual - expected).max()), float(np.abs(expected).max())


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="model/Qwen3-ASR-0.6B")
    parser.add_argument("--audio", action="append", required=True, help="音频文件，可以给出多次")
    parser.add_argument("--seconds", type=float, help="只取开头的若干秒")
    parser.add_argument("--language", help="强制的语言，如 Chinese")
    parser.add_argument("--context", default="", help="上下文")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--work", default="tmp/asr/check", help="Rust 输出的目录")
    parser.add_argument("--no-build", action="store_true")
    args = parser.parse_args()
    model = Path(args.model)
    if not args.no_build:
        subprocess.run(["cargo", "build", "--release", "-p", "nncoss-asr", "--example", "asr_probe"],
                       cwd=ROOT, check=True)
    reference = Reference(model)
    failures = []
    for index, audio in enumerate(args.audio):
        print(f"== {audio}" + (f"（前 {args.seconds} 秒）" if args.seconds else ""))
        rust = {p: probe(model, audio, Path(args.work) / f"{index}-{p}", p, args) for p in ("f32", "int8")}
        f32 = rust["f32"]
        if not np.array_equal(f32["samples"], rust["int8"]["samples"]):
            failures.append("两次读入的采样不同")
        samples = f32["samples"]
        print(f"采样 {len(samples)}（{len(samples) / 16000:.2f} s）")

        mel = reference.mel(samples)
        if mel.shape[1] != f32["mel"].shape[0]:
            failures.append(f"梅尔帧数：Rust {f32['mel'].shape[0]}，参考 {mel.shape[1]}")
            continue
        error, scale = relative(f32["mel"], mel.T.numpy())
        print(f"梅尔特征 {mel.shape[1]} 帧：最大误差 {error:.2e}（量级 {scale:.2f}）")
        if error > 1e-4:
            failures.append(f"梅尔特征误差 {error:.2e}")

        encoded = reference.encoder.forward(mel)
        error, scale = relative(f32["encoder"], encoded.numpy())
        print(f"编码器 {encoded.shape[0]} 个位置：最大误差 {error:.2e}（量级 {scale:.2f}）")
        if f32["encoder"].shape != tuple(encoded.shape) or error > 2e-3 * scale:
            failures.append(f"编码器误差 {error:.2e}")

        prompt = reference.prompt(args.context, encoded.shape[0], args.language)
        same_prompt = prompt == f32["prompt"]
        print(f"提示 {len(prompt)} 个 token：{'一致' if same_prompt else '不一致'}")
        if not same_prompt:
            failures.append("提示 token 不同")
            continue

        inputs = reference.embeddings(prompt, encoded)
        expected_tokens = reference.greedy(inputs, args.max_tokens)
        same = f32["tokens"] == expected_tokens
        text = reference.tokenizer.decode(expected_tokens, skip_special_tokens=True)
        print(f"贪心生成（f32）：Rust {len(f32['tokens'])} 个，参考 {len(expected_tokens)} 个，"
              f"{'完全相同' if same else '不同'}")
        print(f"  参考：{text}")
        print(f"  Rust：{f32['meta']['raw']}")
        if not same or text != f32["meta"]["raw"]:
            failures.append("f32 贪心生成的结果不同")

        for precision in ("f32", "int8"):
            run = rust[precision]
            logits = reference.teacher(inputs, run["tokens"]).numpy()
            error, scale = relative(run["logits"], logits)
            agree = float((run["logits"].argmax(1) == logits.argmax(1)).mean())
            print(f"{precision}：{logits.shape[0]} 步 logits 最大误差 {error:.2e}（量级 {scale:.1f}），"
                  f"argmax 一致 {agree:.0%}；输出：{run['meta']['text']}")
            if precision == "f32" and (error > 2e-3 * scale or agree < 1):
                failures.append(f"f32 logits 误差 {error:.2e}")
    if failures:
        print("不一致：" + "；".join(failures))
        sys.exit(1)
    print("全部一致")


if __name__ == "__main__":
    main()
