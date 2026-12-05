import hashlib
import tempfile
import unittest
from pathlib import Path

import nncoss_package

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "crates" / "nncoss-llm" / "tests" / "fixtures" / "tiny_v1.nncossllm"
TOKENIZER = b'{"version":"1.0","model":{"type":"WordLevel","vocab":{"a":0},"unk_token":"a"}}'
# `nncoss pack tiny_v1.nncossllm --tokenizer <TOKENIZER>` 写出的文件（Rust 的 nncoss_nn::llm::assemble）。
RUST_SHA256 = "2f9648eea12fe83ea38d0106a324f658b9e15d793a676853e6cfb7f22d31bd7d"


class PackageTest(unittest.TestCase):
    def test_matches_the_rust_writer_and_reads_back(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "tiny.nncoss"
            size = nncoss_package.write_llm(output, FIXTURE, TOKENIZER)
            data = output.read_bytes()
            self.assertEqual(size, len(data))
            self.assertEqual(hashlib.sha256(data).hexdigest(), RUST_SHA256)

            manifest, start = nncoss_package.read_manifest(output)
            self.assertEqual(start % nncoss_package.ALIGN, 0)
            self.assertEqual(manifest["kind"], nncoss_package.LLM_KIND)
            self.assertEqual(nncoss_package.read_decoder(output), FIXTURE.read_bytes())
            self.assertEqual(nncoss_package.read_file(output, "tokenizer.json"), TOKENIZER)
            self.assertEqual(b"".join(nncoss_package.decoder_chunks(output, 100)), FIXTURE.read_bytes())
            self.assertEqual(nncoss_package.decoder_head(output, 8), b"NNCSLLM\0")
            self.assertEqual(
                nncoss_package.decoder_sha256(output), hashlib.sha256(FIXTURE.read_bytes()).hexdigest()
            )

            # 截断、不是模型包、文件名不合法时报错，写失败时不留下文件。
            output.write_bytes(data[:-1])
            with self.assertRaises(ValueError):
                nncoss_package.read_decoder(output)
            with self.assertRaises(ValueError):
                nncoss_package.read_manifest(FIXTURE)
            broken = Path(folder) / "broken.nncoss"
            with self.assertRaises(ValueError):
                nncoss_package.write_llm(broken, FIXTURE, TOKENIZER, {"../x": b""})
            with self.assertRaises(ValueError):
                nncoss_package.write_llm(broken, b"not a decoder", TOKENIZER)
            self.assertEqual(sorted(path.name for path in Path(folder).iterdir()), ["tiny.nncoss"])

    def test_decoder_format_follows_the_header_flags(self):
        header = bytearray(FIXTURE.read_bytes()[:64])
        self.assertEqual(nncoss_package.decoder_format(bytes(header)), "f32")
        header[48] = nncoss_package.FLAG_Q4_WEIGHTS
        self.assertEqual(nncoss_package.decoder_format(bytes(header)), "q4")
        header[48] = nncoss_package.FLAG_INT8_WEIGHTS
        self.assertEqual(nncoss_package.decoder_format(bytes(header)), "int8")


if __name__ == "__main__":
    unittest.main()
