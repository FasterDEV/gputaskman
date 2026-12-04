import os
import struct
import tempfile
import unittest

from gputaskman.gguf import _read_cached

U16, I32, STRING = 2, 5, 8


def gguf_bytes(kvs: list[tuple[bytes, bytes]]) -> bytes:
    """A v3 GGUF header with string key/values and no tensors."""
    out = b"GGUF" + struct.pack("<IQQ", 3, 0, len(kvs))
    for key, value in kvs:
        out += struct.pack("<Q", len(key)) + key + struct.pack("<I", STRING) + struct.pack("<Q", len(value)) + value
    return out


def gguf_model(meta: dict, tensors: list[tuple[str, int]]) -> bytes:
    """A whole v3 GGUF file: typed metadata, then tensors of the given byte sizes (zero-filled data).

    Values are str, or (type, int) for numbers, e.g. (U16, 2) for split.count. Sizes are multiples of the
    default 32-byte alignment, so each tensor's size is the gap to the next offset, as in a real file.
    """
    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta))
    for key, value in meta.items():
        out += struct.pack("<Q", len(key)) + key.encode()
        if isinstance(value, str):
            out += struct.pack("<IQ", STRING, len(value.encode())) + value.encode()
        else:
            vtype, number = value
            out += struct.pack("<I", vtype) + struct.pack({U16: "<H", I32: "<i"}[vtype], number)
    offset = 0
    for name, nbytes in tensors:
        out += struct.pack("<Q", len(name)) + name.encode() + struct.pack("<IQIQ", 1, nbytes, 0, offset)
        offset += nbytes
    out += b"\0" * (-len(out) % 32)
    return out + b"\0" * offset


LLM_META = {"general.architecture": "test", "test.block_count": (I32, 2), "test.context_length": (I32, 4096)}


class GgufFileTestCase(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = os.path.join(directory.name, "model.gguf")

    def read(self, data: bytes, size: int | None = None):
        with open(self.path, "wb") as f:
            f.write(data)
            if size:
                f.truncate(size)
        st = os.stat(self.path)
        return _read_cached(self.path, st.st_size, st.st_mtime)


class GgufHeaderTests(GgufFileTestCase):
    def test_reads_string_metadata(self):
        info = self.read(gguf_bytes([(b"general.architecture", b"llama"), (b"general.name", b"Tiny")]))
        self.assertIsNone(info.error)
        self.assertEqual((info.arch, info.name), ("llama", "Tiny"))

    def test_corrupt_key_length_is_an_error_not_a_huge_read(self):
        # A key claiming 8 MiB inside a 9 MiB file: no real key is that long, so stop instead of reading it.
        header = b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", 8 << 20)
        info = self.read(header, size=9 << 20)
        self.assertIsNotNone(info.error)
        self.assertEqual(info.metadata, {})

    def test_huge_string_value_is_skipped_and_parsing_continues(self):
        big = b"x" * (2 << 20)  # e.g. an embedded tokenizer.json
        info = self.read(gguf_bytes([(b"tokenizer.huggingface.json", big), (b"general.name", b"Tiny")]))
        self.assertIsNone(info.error)
        self.assertEqual(info.name, "Tiny")
        self.assertEqual(info.metadata["tokenizer.huggingface.json"], f"<string[{len(big)} bytes]>")

    def test_string_cut_short_is_truncation(self):
        header = gguf_bytes([(b"general.name", b"Tiny")])
        info = self.read(header[:-2])
        self.assertIn("EOFError", info.error)


class GgufWeightTests(GgufFileTestCase):
    """Which tensors llama.cpp puts on the GPU, from the tensor table alone."""

    def test_per_layer_token_embeddings_stay_on_the_cpu(self):
        # Gemma 3n / Qwen4 per-layer embeddings (PLE) are an input table (LLM_TENSOR_LAYER_INPUT), like token_embd.
        info = self.read(gguf_model(LLM_META, [
            ("blk.0.attn_q.weight", 1024), ("blk.1.attn_q.weight", 1024), ("token_embd.weight", 512),
            ("output.weight", 256), ("per_layer_token_embd.weight", 8192)]))
        self.assertIsNone(info.error)
        self.assertEqual(info.ple_bytes, 8192)
        self.assertEqual(info.gpu_weight_bytes(), 1024 + 1024 + 256)

    def test_tied_embeddings_copy_token_embd_but_not_the_per_layer_table(self):
        # No output.weight: llama.cpp puts a copy of token_embd on the GPU as the output head, never the PLE table.
        info = self.read(gguf_model(LLM_META, [
            ("blk.0.attn_q.weight", 1024), ("blk.1.attn_q.weight", 1024), ("token_embd.weight", 512),
            ("per_layer_token_embd.weight", 8192)]))
        self.assertEqual(info.gpu_weight_bytes(), 1024 + 1024 + 512)

    def test_per_layer_embedding_only_file_puts_nothing_on_the_gpu(self):
        # llama.cpp loads a GGUF holding only per_layer_token_embd.weight as an external PLE table (#31185).
        info = self.read(gguf_model({}, [("per_layer_token_embd.weight", 8192)]))
        self.assertEqual(info.kind, "per-layer embeddings")
        self.assertEqual(info.gpu_weight_bytes(), 0)

    def test_split_part_without_layers_is_not_a_whole_non_transformer_model(self):
        # A later part of a split model can hold no blk.N tensors; that does not make everything in it GPU weights.
        info = self.read(gguf_model({"split.no": (U16, 2), "split.count": (U16, 3), "split.tensors.count": (I32, 9)},
                                    [("token_embd.weight", 4096)]))
        self.assertEqual(info.gpu_weight_bytes(), 0)

    def test_non_transformer_files_still_count_every_tensor(self):
        info = self.read(gguf_model({"general.architecture": "clip", "general.type": "mmproj"},
                                    [("v.blk.0.attn_q.weight", 1024), ("mm.0.weight", 512)]))
        self.assertEqual(info.kind, "vision projector")
        self.assertEqual(info.gpu_weight_bytes(), 1536)


if __name__ == "__main__":
    unittest.main()
