"""Tests for personal-vocabulary logit biasing (`nemo_engine.vocabulary`) and its decoder hooks."""

from __future__ import annotations

import contextlib
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

ENGINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE_ROOT))

try:
    import numpy as np

    from nemo_engine import vocabulary

    HAS_NUMPY = True
except ImportError:  # pragma: no cover - plain interpreter without the engine environment
    np = None  # type: ignore[assignment]
    vocabulary = None  # type: ignore[assignment]
    HAS_NUMPY = False

try:
    import mlx.core as mx

    from nemo_engine import cohere_decoder, cohere_v2

    HAS_MLX_DEPS = True
except ImportError:  # pragma: no cover
    mx = None  # type: ignore[assignment]
    cohere_decoder = None  # type: ignore[assignment]
    cohere_v2 = None  # type: ignore[assignment]
    HAS_MLX_DEPS = False

SECRET_TERMS = ("FastKVCache", "NTM2", "Zyxwvu Qrstuv")


class _MapTokenizer:
    """Maps whole terms to scripted token ids (no `.tokens`, so no glued variant)."""

    def __init__(self, table: dict[str, list[int]]):
        self.table = table
        self.calls = 0

    def encode(self, text: str, add_special_tokens: bool = False):
        self.calls += 1
        return SimpleNamespace(ids=list(self.table.get(text, [])))


class _GluedTokenizer:
    """Word-initial pieces carry `▁`; behind a glued prefix the first piece loses it."""

    PIECES = {"▁x": 1, ".": 2, "▁Fa": 10, "Fa": 11, "st": 12, "KV": 13}

    def encode(self, text: str, add_special_tokens: bool = False):
        glued = text.startswith("x.")
        body = text[2:] if glued else text
        pieces = ["▁x", "."] if glued else []
        chunks = [body[i : i + 2] for i in range(0, len(body), 2)]
        for i, chunk in enumerate(chunks):
            pieces.append(chunk if (glued or i) else "▁" + chunk)
        ids = [self.PIECES.setdefault(p, 100 + len(self.PIECES)) for p in pieces]
        return SimpleNamespace(ids=ids, tokens=pieces)


@unittest.skipUnless(HAS_NUMPY, "requires the nemo-engine environment")
class _VocabularyFileCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "vocabulary.txt"
        env = mock.patch.dict(
            os.environ,
            {"NEMO_VOCABULARY_PATH": str(self.path)},
        )
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("NEMO_VOCABULARY_BIAS", None)
        vocabulary.reset_cache()
        self.addCleanup(vocabulary.reset_cache)
        self.tok = _MapTokenizer(
            {
                "FastKVCache": [20, 21, 22],
                "NTM2": [30, 31],
                "Zyxwvu Qrstuv": [40, 41, 42],
                "mbx": [50],
            }
        )

    def write(self, text: str) -> None:
        self.path.write_text(text, encoding="utf-8")


class VocabularyFileTests(_VocabularyFileCase):
    def test_parse_ignores_blanks_comments_duplicates_and_caps_entries(self):
        text = "\n".join(
            ["# personal terms", "", "  FastKVCache  ", "FastKVCache", "   ", "  # not a term"]
            + [f"term{i}" for i in range(vocabulary.MAX_ENTRIES + 50)]
            + ["x" * (vocabulary.MAX_ENTRY_CHARS + 1)]
        )
        entries = vocabulary.parse_entries(text)
        self.assertEqual(entries[0], "FastKVCache")
        self.assertEqual(len(entries), vocabulary.MAX_ENTRIES)
        self.assertEqual(entries.count("FastKVCache"), 1)
        self.assertNotIn("# personal terms", entries)
        self.assertEqual(vocabulary.parse_entries("a   b\n"), ["a b"])
        self.assertEqual(vocabulary.parse_entries("<|special|>\n"), [])

    def test_path_resolution_prefers_explicit_then_data_dir_then_home(self):
        with mock.patch.dict(os.environ, {"NEMO_VOCABULARY_PATH": "/x/v.txt"}):
            self.assertEqual(vocabulary.vocabulary_path(), "/x/v.txt")
        env = {k: v for k, v in os.environ.items() if k != "NEMO_VOCABULARY_PATH"}
        env["NEMO_DATA_DIR"] = "/data"
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertEqual(vocabulary.vocabulary_path(), "/data/vocabulary.txt")
        env.pop("NEMO_DATA_DIR")
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertTrue(
                vocabulary.vocabulary_path().endswith(
                    "Library/Application Support/Nemo/vocabulary.txt"
                )
            )

    def test_absent_empty_comment_only_and_disabled_files_mean_no_bias(self):
        self.assertIsNone(vocabulary.get_bias(self.tok))  # absent
        self.write("")
        self.assertIsNone(vocabulary.get_bias(self.tok))  # empty
        self.write("# only a comment\n\n")
        self.assertIsNone(vocabulary.get_bias(self.tok))  # nothing usable
        self.write("FastKVCache\n")
        self.assertIsNotNone(vocabulary.get_bias(self.tok))
        with mock.patch.dict(os.environ, {"NEMO_VOCABULARY_BIAS": "0"}):
            self.assertIsNone(vocabulary.get_bias(self.tok))
        self.assertIsNone(vocabulary.get_bias(None))
        self.write("unknown term\n")  # tokenizes to nothing
        self.assertIsNone(vocabulary.get_bias(self.tok))

    def test_missing_file_costs_one_stat_and_no_read(self):
        real_stat = os.stat
        with (
            mock.patch.object(vocabulary.os, "stat", wraps=real_stat) as stat,
            mock.patch("builtins.open", side_effect=AssertionError("must not read")),
        ):
            for _ in range(3):
                self.assertIsNone(vocabulary.get_bias(self.tok))
        self.assertEqual(stat.call_count, 3)  # exactly one `os.stat` per call

    def test_compiled_trie_is_cached_by_path_mtime_and_size(self):
        self.write("FastKVCache\nNTM2\n")
        first = vocabulary.get_bias(self.tok)
        calls = self.tok.calls
        real_stat = os.stat
        with (
            mock.patch.object(vocabulary.os, "stat", wraps=real_stat) as stat,
            mock.patch("builtins.open", side_effect=AssertionError("must not re-read")),
        ):
            for _ in range(5):
                self.assertIs(vocabulary.get_bias(self.tok), first)
        self.assertEqual(stat.call_count, 5)
        self.assertEqual(self.tok.calls, calls)  # no re-tokenization either

    def test_hot_reload_on_mtime_size_weight_and_removal(self):
        self.write("FastKVCache\n")
        a = vocabulary.get_bias(self.tok)
        assert a is not None
        self.assertEqual(a.entries, 1)
        # Same size, newer mtime -> recompiled.
        st = os.stat(self.path)
        self.write("NTM2xKVCache\n"[: len("FastKVCache\n")])
        os.utime(self.path, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
        b = vocabulary.get_bias(self.tok)
        self.assertIsNot(b, a)
        # Different size -> recompiled and now contains both terms.
        self.write("FastKVCache\nNTM2\n")
        c = vocabulary.get_bias(self.tok)
        assert c is not None
        self.assertEqual(c.entries, 2)
        self.assertEqual(c.state_after([30]) != 0, True)
        # Weight is part of the key.
        with mock.patch.dict(os.environ, {"NEMO_VOCABULARY_BIAS": "4"}):
            d = vocabulary.get_bias(self.tok)
            assert d is not None
            self.assertEqual(d.weight, 4.0)
        # A different tokenizer must not reuse another tokenizer's ids.
        other = _MapTokenizer({"FastKVCache": [7, 8]})
        e = vocabulary.get_bias(other)
        assert e is not None
        self.assertNotEqual(e.state_after([7]), 0)
        self.assertEqual(e.state_after([20]), 0)
        # Removal switches biasing off again.
        self.path.unlink()
        self.assertIsNone(vocabulary.get_bias(self.tok))

    def test_oversized_file_is_ignored_and_weight_is_clamped(self):
        self.write("a\n" * (vocabulary.MAX_FILE_BYTES))
        self.assertIsNone(vocabulary.get_bias(self.tok))
        for raw, expected in (
            ("", vocabulary.DEFAULT_WEIGHT),
            ("abc", vocabulary.DEFAULT_WEIGHT),
            ("nan", vocabulary.DEFAULT_WEIGHT),
            ("-3", 0.0),
            ("1000", vocabulary.MAX_WEIGHT),
            ("3.5", 3.5),
        ):
            with mock.patch.dict(os.environ, {"NEMO_VOCABULARY_BIAS": raw}):
                self.assertEqual(vocabulary.resolve_weight(), expected, raw)

    def test_terms_are_never_written_to_stdout_or_stderr(self):
        self.write("\n".join(SECRET_TERMS) + "\n")
        tok = _MapTokenizer({"FastKVCache": [20, 21], "NTM2": [30], "Zyxwvu Qrstuv": [40, 41]})
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            bias = vocabulary.get_bias(tok)
            assert bias is not None
            bias.state_after([20, 21])
            repr(bias)
        for term in SECRET_TERMS:
            self.assertNotIn(term, out.getvalue() + err.getvalue())
        self.assertNotIn("FastKVCache", repr(bias))

    def test_glued_spelling_is_a_second_variant(self):
        tok = _GluedTokenizer()
        variants = vocabulary._token_variants("FaKV", tok)
        self.assertEqual(len(variants), 2)
        standalone, glued = variants
        self.assertNotEqual(standalone[0], glued[0])  # `▁Fa` versus `Fa`
        self.assertEqual(standalone[1:], glued[1:])


class AutomatonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not HAS_NUMPY:
            raise unittest.SkipTest("requires the nemo-engine environment")

    def build(self, *sequences, weight=2.5):
        return vocabulary.VocabularyBias([tuple(s) for s in sequences], weight, len(sequences))

    def test_matching_path_follows_the_trie_and_falls_back_on_a_mismatch(self):
        bias = self.build([1, 2, 3])
        s1 = bias.step(0, 1)
        s2 = bias.step(s1, 2)
        s3 = bias.step(s2, 3)
        self.assertEqual([bias.step(0, 1) != 0, s2 != s1, s3 != s2], [True, True, True])
        self.assertEqual(bias.step(s2, 9), 0)  # dead end: nothing owed afterwards
        self.assertEqual(bias.step(s3, 9), 0)
        self.assertEqual(bias.states_along([1, 2, 9, 1]), [0, s1, s2, 0, s1])
        self.assertEqual(bias.state_after([1, 2, 9, 1]), s1)

    def test_failure_links_recover_overlapping_terms(self):
        bias = self.build([1, 2, 3], [2, 3, 4], [3, 4, 5])
        # `1 2 3` also ends a prefix of `2 3 4`... reading `1 2 3 4` must reach the end of `2 3 4`.
        state = bias.state_after([1, 2, 3, 4])
        self.assertEqual(state, bias.state_after([2, 3, 4]))
        # and the continuation `5` is still rewarded because `3 4 5` is a term.
        self.assertIn(5, bias.reward_ids(state).tolist())

    def test_rewards_are_children_along_the_failure_chain_without_duplicates(self):
        bias = self.build([1, 2, 3], [2, 9], [7])
        at_one = bias.step(0, 1)
        # Inside `1 ...`: continue with 2, or (via the failure link / root) start 1, 2 or 7.
        self.assertEqual(bias.reward_ids(at_one).tolist(), [1, 2, 7])
        self.assertEqual(bias.reward_ids(0).tolist(), [1, 2, 7])
        at_one_two = bias.step(at_one, 2)
        self.assertEqual(bias.reward_ids(at_one_two).tolist(), [1, 2, 3, 7, 9])

    def test_bonus_never_grows_with_depth_and_is_never_a_penalty(self):
        bias = self.build([1, 2, 3, 4, 5], weight=2.5)
        for depth, state in enumerate(bias.states_along([1, 2, 3, 4])):
            with self.subTest(depth=depth):
                # Only the continuation (and the root start) is rewarded, at the same weight;
                # no token is ever pushed below its own logit, however deep the match is.
                expected = [1] if depth == 0 else sorted({1, depth + 1})
                self.assertEqual(bias.reward_ids(state).tolist(), expected)
        self.assertEqual(bias.weight, 2.5)


@unittest.skipUnless(HAS_MLX_DEPS, "requires mlx/numpy nemo-engine environment")
class LogitBiasTests(unittest.TestCase):
    def build(self, *sequences, weight=2.5):
        return vocabulary.VocabularyBias([tuple(s) for s in sequences], weight, len(sequences))

    @staticmethod
    def row(size: int, **scores: float):
        values = np.full(size, -5.0, dtype=np.float32)
        for index, value in scores.items():
            values[int(index[1:])] = value
        return mx.array(values)

    def test_a_close_competitor_flips_to_the_listed_token(self):
        bias = self.build([20, 21, 22], weight=2.5)
        close = self.row(32, t20=4.0, t7=5.0)  # rival leads by 1.0 < 2.5
        far = self.row(32, t20=4.0, t7=9.0)  # rival leads by 5.0 > 2.5
        self.assertEqual(int(mx.argmax(close).item()), 7)
        self.assertEqual(bias.argmax_token(close, 0), 20)
        self.assertEqual(bias.argmax_token(far, 0), 7)  # evidence still wins

    def test_a_multi_token_identifier_is_written_where_greedy_mangles_it(self):
        # Scripted decoder: at each position the right piece trails a rival by 1.0.
        bias = self.build([20, 21, 22], weight=2.5)
        script = [(20, 7), (21, 8), (22, 9)]

        def greedy(use_bias):
            out, state = [], 0
            for target, rival in script:
                logits = self.row(32, **{f"t{target}": 4.0, f"t{rival}": 5.0})
                tok = (
                    bias.argmax_token(logits, state)
                    if use_bias
                    else int(mx.argmax(logits).item())
                )
                out.append(tok)
                state = bias.step(state, tok)
            return out

        self.assertEqual(greedy(False), [7, 8, 9])
        self.assertEqual(greedy(True), [20, 21, 22])

    def test_a_false_partial_prefix_does_not_trap_decoding(self):
        bias = self.build([20, 21, 22, 23], weight=2.5)
        state = 0
        # `20 21 22` matched, then the audio clearly says 9 (rival leads by 4.0 > weight).
        for tok in (20, 21, 22):
            state = bias.step(state, tok)
        logits = self.row(32, t23=1.0, t9=5.0)
        self.assertEqual(bias.argmax_token(logits, state), 9)
        state = bias.step(state, 9)
        self.assertEqual(state, 0)  # accumulated partial credit is cancelled by the reset
        # Afterwards a root-level decision gets the same single `weight`, not a leftover.
        self.assertEqual(bias.reward_ids(state).tolist(), [20])
        self.assertEqual(bias.argmax_token(self.row(32, t20=1.0, t9=4.0), state), 9)
        # Deep in the match the pull is still only `weight`: a rival 3.0 ahead keeps winning.
        deep = bias.state_after([20, 21, 22])
        self.assertEqual(bias.argmax_token(self.row(32, t23=1.0, t9=4.0), deep), 9)
        self.assertEqual(bias.argmax_token(self.row(32, t23=1.0, t9=3.0), deep), 23)

    def test_batched_rows_match_the_one_token_at_a_time_choice(self):
        rng = np.random.default_rng(3)
        bias = self.build([20, 21, 22], [30, 31], [40], weight=3.0)
        tokens = [20, 21, 5, 30, 31, 40, 20, 21, 22, 6]
        states = bias.states_along(tokens)
        logits = mx.array(rng.normal(size=(len(states), 48)).astype(np.float32) * 2.0)
        batched = bias.argmax_rows(logits, states)
        single = [bias.argmax_token(logits[i], s) for i, s in enumerate(states)]
        self.assertEqual(batched, single)
        self.assertNotEqual(batched, mx.argmax(logits, axis=-1).tolist())

    def test_bf16_logits_and_out_of_range_ids_are_handled(self):
        bias = self.build([20, 99999], weight=2.5)
        logits = mx.array(np.zeros((2, 32), dtype=np.float32)).astype(mx.bfloat16)
        logits = logits.at[:, 7].add(1.0)
        self.assertEqual(bias.argmax_rows(logits, [0, 0]), [20, 20])
        self.assertEqual(bias.argmax_token(logits[0], 0), 20)


def _tiny_config():
    return cohere_v2.ModelConfig(
        encoder_config={
            "hidden_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "intermediate_size": 128,
            "attention_bias": False,
            "mlp_bias": True,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {"rope_theta": 10000.0},
            "convolution_bias": True,
            "conv_kernel_size": 3,
            "subsampling_factor": 4,
            "subsampling_conv_channels": 16,
            "subsampling_conv_kernel_size": 3,
            "subsampling_conv_stride": 2,
            "num_mel_bins": 16,
        },
        decoder_config={
            "vocab_size": 64,
            "hidden_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "intermediate_size": 128,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {"rope_theta": 10000.0},
            "attention_bias": False,
            "mlp_bias": False,
            "max_position_embeddings": 128,
            "encoder_hidden_size": 64,
        },
        vocab_size=64,
        tie_word_embeddings=True,
        eos_token_id=3,
        decoder_start_token_id=4,
    )


class _TinyTokenizer(_MapTokenizer):
    def get_vocab(self):
        return {",": 10, ".": 11, "\u2581that": 20, "\u2581That": 21}


@unittest.skipUnless(HAS_MLX_DEPS, "requires mlx/numpy nemo-engine environment")
class BiasedDecodingEquivalenceTests(_VocabularyFileCase):
    """`verify_and_continue` under bias must equal greedy decoding from scratch."""

    def setUp(self):
        super().setUp()
        self.prev_dev = mx.default_device()
        mx.set_default_device(mx.cpu)
        self.addCleanup(mx.set_default_device, self.prev_dev)

    def make_model(self, mode: str, *, optimize: bool = True, seed: int = 123):
        mx.random.seed(seed)
        model = cohere_v2.CohereAsrV2Model(_tiny_config())
        params = [
            (k, v.astype(mx.bfloat16)) for k, v in cohere_v2.tree_flatten(model.parameters())
        ]
        model.load_weights(params)
        tok = _TinyTokenizer({"alpha": [20, 21, 22], "beta": [30, 31], "gamma": [40]})
        model._tokenizer = tok
        if optimize:
            model.model["decoder"].optimize(
                quantize=(mode == "q8"), mode=mode, tokenizer=tok
            )
        mx.eval(model.parameters())
        mem = mx.random.normal((1, 20, 64), dtype=mx.bfloat16)
        val = mx.ones((1, 20), dtype=mx.bool_)
        mx.eval(mem, val)
        return model, mem, val

    @staticmethod
    def drafts(ref):
        n = len(ref)
        return [
            [],
            list(ref),
            list(ref[:-4]),
            list(ref[:4]) + [(ref[4] + 9) % 60 + 4] + list(ref[5:]),
            list(ref[:4]) + [10] + list(ref[4:]),
            list(ref[:4]) + list(ref[5:]),
            list(ref[:3]) + [55] + list(ref[4:10]) + [56] + list(ref[11:]),
            [15 + (i * 7) % 40 for i in range(n)],
            list(ref[: n // 2]) + [20, 21, 22] + list(ref[n // 2 :]),
            [20, 21, 22, 21, 20],
            [30, 31, 40],
        ]

    def test_absent_or_empty_vocabulary_is_a_bit_identical_no_op(self):
        for mode in ("bf16", "q8"):
            model, mem, val = self.make_model(mode)
            prompt = [4, 5, 6, 7]
            with self.subTest(mode=mode):
                baseline = model.decode_greedy(mem, val, prompt, max_tokens=20)
                self.assertGreaterEqual(len(baseline), 10)
                trap = mock.patch.object(
                    vocabulary.VocabularyBias,
                    "argmax_rows",
                    side_effect=AssertionError("tensor path must stay untouched"),
                )
                trap_row = mock.patch.object(
                    vocabulary.VocabularyBias,
                    "argmax_token",
                    side_effect=AssertionError("tensor path must stay untouched"),
                )
                for content in (None, "", "\n# nothing\n"):
                    if content is None:
                        self.path.unlink(missing_ok=True)
                    else:
                        self.write(content)
                    with trap, trap_row:
                        self.assertEqual(
                            model.decode_greedy(mem, val, prompt, max_tokens=20), baseline
                        )
                        for draft in self.drafts(baseline):
                            self.assertEqual(
                                model.verify_and_continue(mem, val, prompt, draft, max_tokens=20),
                                baseline,
                            )

    def test_zero_bonus_is_also_a_no_op(self):
        model, mem, val = self.make_model("bf16")
        prompt = [4, 5, 6, 7]
        baseline = model.decode_greedy(mem, val, prompt, max_tokens=20)
        self.write("alpha\nbeta\n")
        with mock.patch.dict(os.environ, {"NEMO_VOCABULARY_BIAS": "0"}):
            self.assertEqual(model.decode_greedy(mem, val, prompt, max_tokens=20), baseline)

    def _assert_verify_equals_greedy(self, model, mem, val, prompt):
        ref = model.decode_greedy(mem, val, prompt, max_tokens=20)
        self.assertGreaterEqual(len(ref), 6)
        checked = 0
        for draft in self.drafts(ref):
            for max_tokens in (20, 6):
                got = model.verify_and_continue(mem, val, prompt, draft, max_tokens=max_tokens)
                self.assertEqual(got, ref[:max_tokens], (draft, max_tokens))
                checked += 1
        self.assertGreater(checked, 10)
        return ref

    def test_verify_and_continue_equals_biased_greedy_for_every_draft(self):
        prompt = [4, 5, 6, 7]
        for mode in ("bf16", "q8"):
            for weight in ("2.5", "6"):
                model, mem, val = self.make_model(mode)
                unbiased = model.decode_greedy(mem, val, prompt, max_tokens=20)
                self.write("alpha\nbeta\ngamma\n")
                with self.subTest(mode=mode, weight=weight):
                    with mock.patch.dict(os.environ, {"NEMO_VOCABULARY_BIAS": weight}):
                        ref = self._assert_verify_equals_greedy(model, mem, val, prompt)
                        if weight == "6":
                            # The bias must really change the output, otherwise the
                            # equivalence above would hold vacuously.
                            self.assertNotEqual(ref, unbiased)
                            self.assertTrue(
                                any(t in ref for t in (20, 30, 40)), ref
                            )
                self.path.unlink()

    def test_unfused_fallback_path_matches_too(self):
        prompt = [4, 5, 6, 7]
        model, mem, val = self.make_model("bf16", optimize=False)
        self.write("alpha\nbeta\ngamma\n")
        with mock.patch.dict(os.environ, {"NEMO_VOCABULARY_BIAS": "6"}):
            ref = self._assert_verify_equals_greedy(model, mem, val, prompt)
        self.path.unlink()
        self.assertNotEqual(model.decode_greedy(mem, val, prompt, max_tokens=20), ref)

    def test_optimized_and_unfused_decoders_agree_under_bias(self):
        prompt = [4, 5, 6, 7]
        fused, mem, val = self.make_model("bf16", optimize=True)
        plain, mem2, val2 = self.make_model("bf16", optimize=False)
        self.write("alpha\nbeta\ngamma\n")
        with mock.patch.dict(os.environ, {"NEMO_VOCABULARY_BIAS": "6"}):
            a = fused.decode_greedy(mem, val, prompt, max_tokens=20)
            b = plain.decode_greedy(mem2, val2, prompt, max_tokens=20)
        self.assertEqual(a[:6], b[:6])

    def test_the_whole_decode_keeps_one_batched_verify_pass(self):
        model, mem, val = self.make_model("bf16")
        prompt = [4, 5, 6, 7]
        self.write("alpha\nbeta\ngamma\n")
        with mock.patch.dict(os.environ, {"NEMO_VOCABULARY_BIAS": "6"}):
            ref = model.decode_greedy(mem, val, prompt, max_tokens=20)
            backend = model.model["decoder"]._optimized
            with mock.patch.object(
                backend, "forward_hidden", wraps=backend.forward_hidden
            ) as forward:
                out = model.verify_and_continue(mem, val, prompt, list(ref), max_tokens=len(ref))
            self.assertEqual(out, ref)
            # A fully matching draft is verified by exactly one multi-token forward pass.
            self.assertEqual(forward.call_count, 1)
            self.assertEqual(forward.call_args.args[0].shape[1], len(prompt) + len(ref))

    def test_editing_the_file_changes_the_next_decode_without_a_restart(self):
        model, mem, val = self.make_model("bf16")
        prompt = [4, 5, 6, 7]
        with mock.patch.dict(os.environ, {"NEMO_VOCABULARY_BIAS": "6"}):
            before = model.decode_greedy(mem, val, prompt, max_tokens=20)
            self.write("alpha\nbeta\ngamma\n")
            biased = model.decode_greedy(mem, val, prompt, max_tokens=20)
            self.assertNotEqual(biased, before)
            self.path.unlink()
            self.assertEqual(model.decode_greedy(mem, val, prompt, max_tokens=20), before)


def _oracle_rewards(history: list[int], entries: list[list[int]]) -> set[int]:
    """Independent reference: every token that extends a listed term from some suffix of
    `history` (the empty suffix included), found by brute force instead of an automaton."""
    out: set[int] = set()
    for entry in entries:
        for k in range(0, min(len(history), len(entry) - 1) + 1):
            if k == 0 or history[-k:] == entry[:k]:
                out.add(entry[k])
    return out


class _BigramModel:
    """Teacher-forced bigram language model: the logits of a position depend on one token."""

    def __init__(self, table: "np.ndarray", entries: list[list[int]], weight: float):
        self.table = table
        self.entries = entries
        self.weight = weight
        self.eos = 3

    def oracle(self, prompt: list[int], max_tokens: int, *, biased: bool = True):
        out: list[int] = []
        prev = prompt[-1]
        for _ in range(max_tokens):
            logits = self.table[prev].astype(np.float32).copy()
            if biased:
                for tok in _oracle_rewards(out, self.entries):
                    logits[tok] += self.weight
            tok = int(np.argmax(logits))
            if tok == self.eos:
                break
            out.append(tok)
            prev = tok
        return out


@unittest.skipUnless(HAS_MLX_DEPS, "requires mlx/numpy nemo-engine environment")
class ScriptedBigramEquivalenceTests(_VocabularyFileCase):
    """Exactness of the decoder hooks against an independent brute-force oracle."""

    VOCAB = 40

    class _Cfg:
        eos_token_id = 3
        tie_word_embeddings = True

    def make_backend_and_model(self, table):
        outer = self
        table_mx = mx.array(table).astype(mx.bfloat16)

        class Backend:
            n_layers = 2
            _compiled_step_fn = None
            edit_tables = cohere_decoder.TokenizerEditTables(None)
            forwards: list[int] = []
            step_greedy_loop = cohere_decoder.OptimizedDecoderBackend.step_greedy_loop
            _step_greedy_loop_biased = cohere_decoder.OptimizedDecoderBackend._step_greedy_loop_biased

            def forward_hidden(self, ids, memory, valid, cache, *, all_valid=None):
                n = int(ids.shape[1])
                self.forwards.append(n)
                for layer in cache:
                    layer["self"].offset += n
                return ids[..., None].astype(mx.float32)

            def project_logits(self, hidden, tie, proj_out, *, start_pos=0):
                h = hidden[:, start_pos:] if start_pos != 0 else hidden
                return table_mx[h[..., 0].astype(mx.int32)]

        class Model:
            config = outer._Cfg()
            _tokenizer = _MapTokenizer({})

            def _token_budget(self, prompt_ids, max_tokens):
                return max_tokens

        return Backend(), Model()

    def run_case(self, seed: int, weight: float, entries: list[list[int]]):
        rng = np.random.default_rng(seed)
        table = (rng.normal(size=(self.VOCAB, self.VOCAB)) * 1.5).astype(np.float32)
        table[:, 3] -= 2.0  # end of text is not the first choice
        table = np.asarray(mx.array(table).astype(mx.bfloat16).astype(mx.float32))
        backend, model = self.make_backend_and_model(table)
        names = [f"t{i}" for i in range(len(entries))]
        model._tokenizer = _MapTokenizer(dict(zip(names, entries)))
        self.write("\n".join(names) + "\n")
        oracle = _BigramModel(table, entries, weight)
        prompt = [4, 5, 6, 7]
        mem = mx.zeros((1, 4, 8), dtype=mx.bfloat16)
        results = []
        with mock.patch.dict(os.environ, {"NEMO_VOCABULARY_BIAS": str(weight)}):
            vocabulary.reset_cache()
            want = oracle.oracle(prompt, 24)
            plain = oracle.oracle(prompt, 24, biased=False)
            got = cohere_decoder.decode_greedy_optimized(
                model, backend, mem, None, prompt, max_tokens=24
            )
            self.assertEqual(got, want, f"seed={seed} weight={weight}")
            rng2 = np.random.default_rng(seed + 1000)
            drafts = [
                [],
                list(want),
                list(want[:-3]),
                list(plain),
                list(plain[:6]) + list(want[6:]),
                list(want[:4]) + [int(rng2.integers(5, self.VOCAB))] + list(want[5:]),
                list(want[:4]) + [9] + list(want[4:]),
                list(want[:3]) + list(want[5:]),
                list(want[:2]) + [11, 12] + list(want[4:10]) + [13] + list(want[11:]),
                [int(t) for t in rng2.integers(5, self.VOCAB, size=len(want))],
            ]
            for entry in entries[:2]:
                drafts.append(list(entry) + list(want))
                drafts.append(list(want[:3]) + list(entry) + list(want[3:]))
            for draft in drafts:
                for max_tokens in (24, 5):
                    out = cohere_decoder.verify_and_continue_optimized(
                        model, backend, mem, None, prompt, draft, max_tokens=max_tokens
                    )
                    self.assertEqual(out, want[:max_tokens], (seed, weight, draft, max_tokens))
                    results.append(out)
        return want, plain

    def test_decode_and_verify_match_a_brute_force_oracle(self):
        influenced = interior = 0
        for seed in range(24):
            rng = np.random.default_rng(seed)
            for weight in (1.0, 2.5, 6.0):
                entries = [
                    [int(t) for t in rng.integers(5, self.VOCAB, size=int(rng.integers(2, 6)))]
                    for _ in range(int(rng.integers(2, 5)))
                ]
                entries.append(entries[0][1:] + [int(rng.integers(5, self.VOCAB))])  # overlap
                want, plain = self.run_case(seed, weight, entries)
                influenced += want != plain
                interior += any(
                    k > 0
                    for i in range(len(want))
                    for k in range(1, min(i, 5) + 1)
                    if any(want[i - k : i] == e[:k] and want[i] == e[k] for e in entries if k < len(e))
                )
        # The bias must matter in many cases and often inside a partially matched term,
        # otherwise passing equivalence would be vacuous.
        self.assertGreater(influenced, 12)
        self.assertGreater(interior, 12)

    def test_verification_is_one_forward_pass_when_the_draft_is_right(self):
        rng = np.random.default_rng(5)
        entries = [[11, 12, 13], [20, 21]]
        table = (rng.normal(size=(self.VOCAB, self.VOCAB)) * 1.5).astype(np.float32)
        table[:, 3] -= 2.0
        table = np.asarray(mx.array(table).astype(mx.bfloat16).astype(mx.float32))
        backend, model = self.make_backend_and_model(table)
        model._tokenizer = _MapTokenizer({"a": entries[0], "b": entries[1]})
        self.write("a\nb\n")
        prompt = [4, 5, 6, 7]
        mem = mx.zeros((1, 4, 8), dtype=mx.bfloat16)
        with mock.patch.dict(os.environ, {"NEMO_VOCABULARY_BIAS": "3"}):
            vocabulary.reset_cache()
            want = _BigramModel(table, entries, 3.0).oracle(prompt, 12)
            # Stop the reference before EOS so `verify` ends after its single pass.
            backend.forwards.clear()
            out = cohere_decoder.verify_and_continue_optimized(
                model, backend, mem, None, prompt, list(want), max_tokens=len(want)
            )
        self.assertEqual(out, want)
        self.assertEqual(backend.forwards, [len(prompt) + len(want)])


def _installed_cohere_tokenizer():
    """The real Cohere tokenizer when this Mac has the model installed, else `None`."""
    if not HAS_MLX_DEPS:
        return None
    import glob

    from tokenizers import Tokenizer

    pattern = os.path.expanduser("~/Library/Application Support/Nemo/models/*/tokenizer.json")
    for path in sorted(glob.glob(pattern)):
        try:
            tokenizer = Tokenizer.from_file(path)
        except Exception:
            continue
        if tokenizer.get_vocab_size() == 16384:
            return tokenizer
    return None


@unittest.skipUnless(HAS_MLX_DEPS, "requires mlx/numpy nemo-engine environment")
class InstalledTokenizerTests(_VocabularyFileCase):
    def setUp(self):
        super().setUp()
        self.real = _installed_cohere_tokenizer()
        if self.real is None:
            self.skipTest("Cohere tokenizer is not installed on this machine")

    def test_identifiers_compile_to_word_initial_and_glued_spellings(self):
        for term in ("FastKVCache", "NTM2", "SwiGLU", "mbx", "Nemo"):
            with self.subTest(term=term):
                variants = vocabulary._token_variants(term, self.real)
                ids = tuple(self.real.encode(term, add_special_tokens=False).ids)
                self.assertEqual(variants[0], ids)
                self.assertEqual(len(variants), 2)
                self.assertEqual(variants[1][1:], ids[1:])
                self.assertNotEqual(variants[1][0], ids[0])

    def test_compiled_vocabulary_rewards_the_next_piece_of_a_written_identifier(self):
        self.write("FastKVCache\nWill Cygan\n")
        bias = vocabulary.get_bias(self.real)
        assert bias is not None
        ids = tuple(self.real.encode("FastKVCache", add_special_tokens=False).ids)
        state = bias.state_after(ids[:2])
        self.assertIn(ids[2], bias.reward_ids(state).tolist())
        self.assertEqual(bias.state_after(list(ids) + [1]), 0)


if __name__ == "__main__":
    unittest.main()
