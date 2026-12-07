"""Unit tests for Nemo Twin binary protocol, full-span CTC alignment, and kernel math."""

from pathlib import Path
import socket
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))

from twin_engine import ctc, protocol, scheduler, scoring


class ProtocolTests(unittest.TestCase):
    def test_crc32_matches_rust_standard_vector(self):
        self.assertEqual(protocol.crc32_bytes(b"123456789"), 0xCBF43926)

    def test_uds_frame_roundtrip(self):
        a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            m = protocol.FinalMetrics(
                encode_ms=6.5,
                ctc_ms=0.8,
                score_ms=19.2,
                pending_ms=1.4,
                total_engine_ms=27.9,
                preview_work_ms=340.0,
                phys_footprint_mb=19120.5,
                pulse_updates=28,
                commit_updates=5,
                decision_code=int(protocol.Decision.CTC_SPAN),
                streamed=1,
                output_tokens=34,
                total_samples_16k=160000,
            )
            payload = protocol.encode_final_text("Move the review to Thursday at three.", m)
            protocol.write_frame(a, protocol.Op.FINAL_TEXT, protocol.FLAG_WANT_DRAFT, 42, payload)
            op, flags, sid, got = protocol.read_frame(b)
            self.assertEqual(op, protocol.Op.FINAL_TEXT)
            self.assertEqual(flags, protocol.FLAG_WANT_DRAFT)
            self.assertEqual(sid, 42)
            self.assertEqual(got, payload)
        finally:
            a.close()
            b.close()


class CtcSpanAlignmentTests(unittest.TestCase):
    def test_full_window_rejects_earlier_word_error_even_if_ending_matches(self):
        # Classic v1 2-word same_ending() blind spot: "Tuesday" vs "Thursday" while ending matches!
        res = ctc.align_span(
            "Move the review to Tuesday at three.",
            "move the review to thursday at three",
            full_window=True,
            prev_ctc_words=("move", "the", "review", "to", "tuesday", "at", "three"),
        )
        self.assertFalse(res.accepted)
        self.assertEqual(res.reason, "acoustic_revision")
        self.assertLess(res.match_ratio, 0.7)

    def test_ctc_delta_accepts_stable_50m_quirk_already_verified_by_30b(self):
        # 50M CTC consistently misspells "translucent" while 30B already got it right -> no false rescore!
        res = ctc.align_span(
            "Stir in the garlic after the onion becomes translucent because garlic burns quickly.",
            "stir in the garlic after the onion becomes translucant because garlic burns quickly",
            full_window=True,
            prev_ctc_words=(
                "stir", "in", "the", "garlic", "after", "the", "onion",
                "becomes", "translucant", "because", "garlic", "burns", "quickly",
            ),
        )
        self.assertTrue(res.accepted)
        self.assertEqual(res.reason, "ctc_stable")

    def test_full_window_accepts_exact_normalized_span(self):
        res = ctc.align_span(
            "Move the review to Thursday at three.",
            "move the review to thursday at three",
            full_window=True,
        )
        self.assertTrue(res.accepted)
        self.assertEqual(res.reason, "span_exact")

    def test_windowed_tail_rejects_abrupt_new_trailing_word(self):
        res = ctc.align_span(
            "Move the review to Thursday at",
            "review to thursday at three",
            full_window=False,
        )
        self.assertFalse(res.accepted)
        self.assertEqual(res.reason, "ending_mismatch")

    def test_windowed_tail_rejects_interior_substitution_despite_matching_ending(self):
        res = ctc.align_span(
            "We moved the project review to Tuesday afternoon at three.",
            "the project review to thursday afternoon at three",
            full_window=False,
        )
        self.assertFalse(res.accepted)
        self.assertEqual(res.reason, "interior_mismatch")

    def test_windowed_tail_accepts_clean_suffix_with_clipped_leading_word(self):
        res = ctc.align_span(
            "We moved the project review to Thursday afternoon at three.",
            "ject review to thursday afternoon at three",
            full_window=False,
        )
        self.assertTrue(res.accepted)
        self.assertEqual(res.reason, "span_exact")

    def test_ctc_delta_accepts_final_word_completion_with_stable_interior(self):
        # 30B already predicted "meeting" when CTC still had partial "me", while an interior 50M
        # quirk ("excaavation" at index 1, past clipped index 0) stays unchanged.
        res = ctc.align_span(
            "forcing another round of excavation before the next meeting.",
            "of excaavation before the next meeting",
            full_window=False,
            prev_ctc_words=("round", "of", "excaavation", "before", "the", "next", "me"),
        )
        self.assertTrue(res.accepted)
        self.assertEqual(res.reason, "ctc_stable")

    def test_ctc_delta_still_rejects_interior_revision_when_final_word_completes(self):
        # Even if final word completes ("thr" -> "three"), an interior revision ("tuesday" -> "thursday") MUST reject!
        res = ctc.align_span(
            "Move the review to Tuesday at three.",
            "move the review to thursday at three",
            full_window=True,
            prev_ctc_words=("move", "the", "review", "to", "tuesday", "at", "thr"),
        )
        self.assertFalse(res.accepted)
        self.assertEqual(res.reason, "acoustic_revision")

    def test_align_span_rejects_trailing_hyphenated_partial_proposal(self):
        res = ctc.align_span(
            "several scheduled reports arrived later than ex-",
            "several scheduled reports arrived later than ex",
            full_window=True,
            prev_ctc_words=("several", "scheduled", "reports", "arrived", "later", "than", "ex"),
        )
        self.assertFalse(res.accepted)
        self.assertEqual(res.reason, "partial_hyphen")

    def test_ctc_delta_rejects_short_prev_ctc_missing_earlier_words(self):
        # full_window=True: earlier CTC insertion (5 -> 7 words) must NOT clamp overlap and accept!
        res_full = ctc.align_span(
            "Move the review to Thursday at three.",
            "move the review to thursdy at three",
            full_window=True,
            prev_ctc_words=("review", "to", "thursdy", "at", "three"),
        )
        self.assertFalse(res_full.accepted)
        self.assertEqual(res_full.reason, "acoustic_revision")
        # full_window=False: prev_ctc shorter than required windowed tail (len(heard)-1) must reject!
        res_win = ctc.align_span(
            "We moved the project review to Thursday afternoon at three.",
            "the project review to thursdy afternoon at three",
            full_window=False,
            prev_ctc_words=("afternoon", "at", "three"),
        )
        self.assertFalse(res_win.accepted)
        self.assertEqual(res_win.reason, "acoustic_revision")
        # 2b new trailing word in full_window=True still accepts when prev_ctc matches full interior.
        res_2b = ctc.align_span(
            "Move the review to Thursday at three.",
            "move the review to thursdy at three",
            full_window=True,
            prev_ctc_words=("move", "the", "review", "to", "thursdy", "at"),
        )
        self.assertTrue(res_2b.accepted)
        self.assertEqual(res_2b.reason, "ctc_stable")

    def test_align_span_escalates_weak_or_repeated_2word_anchor_to_3_or_4_words(self):
        # Regression for dev-other-1630-141772-0018.wav ("...Lord, have mercy on me."):
        # 2-word anchor ("on","me") has only 4 alnum chars, but 3-word ("mercy","on","me")
        # has 9 chars and is unique across the full verbatim span -> must accept!
        res_weak = ctc.align_span(
            "How happy and calm I should be if I could now say, Lord, have mercy on me.",
            "lord have mercy on me",
            full_window=False,
        )
        self.assertTrue(res_weak.accepted)
        self.assertEqual(res_weak.reason, "span_exact")

        # Repeated 2-word phrase ("hate her, hate her") with a 4-word window escalates cleanly,
        # while a 2-word-only window ("hate her") still rejects as non_unique_anchor!
        res_rep_ok = ctc.align_span(
            "If I could stoop to hate, I should hate her, hate her.",
            "should hate her hate her",
            full_window=False,
        )
        self.assertTrue(res_rep_ok.accepted)
        self.assertEqual(res_rep_ok.reason, "span_exact")

        res_rep_short = ctc.align_span(
            "If I could stoop to hate, I should hate her, hate her.",
            "hate her",
            full_window=False,
        )
        self.assertFalse(res_rep_short.accepted)
        self.assertEqual(res_rep_short.reason, "non_unique_anchor")

        # Genuinely weak 2-word utterance with no longer anchor still rejects as weak_anchor.
        res_still_weak = ctc.align_span("On me.", "on me", full_window=True)
        self.assertFalse(res_still_weak.accepted)
        self.assertEqual(res_still_weak.reason, "weak_anchor")

    def test_count_new_words_handles_windowed_tails(self):
        prev = ("leave", "the", "blue", "watering", "can")
        self.assertEqual(ctc.count_new_words(prev, ("blue", "watering", "can")), 0)
        self.assertEqual(ctc.count_new_words(prev, ("blue", "watering", "can", "beside", "the")), 2)
        self.assertEqual(
            ctc.count_new_words(prev, ("watering", "can", "beside", "the", "gate", "and", "close")),
            5,
        )
        # Prefer 3-word anchor on prev[:-1] ("to","close","the") over 1-letter partial "g" matching left edge!
        self.assertEqual(
            ctc.count_new_words(
                ("remember", "to", "close", "the", "g"),
                ("g", "and", "remember", "to", "close", "the", "garden"),
            ),
            0,
        )
        # Interior 1-word CTC jitter ("can" -> "and") must still anchor on ("blue","watering")!
        self.assertEqual(
            ctc.count_new_words(
                ("the", "blue", "watering", "can", "be"),
                ("the", "blue", "watering", "and", "beside"),
            ),
            0,
        )


class SchedulerTailRegressionTests(unittest.TestCase):
    def test_initial_commit_waits_for_min_rows(self):
        # Regression: 956 ms pulse has 12 rows (too short for initial_commit's >12 row guard).
        self.assertFalse(
            scheduler.should_commit_pulse(
                saved_exists=False,
                elapsed_ms=956,
                total_rows=12,
                ctc_words=("stir", "in", "the", "gar"),
                new_words=4,
                last_word_change_ms=956,
                last_commit_ms=0,
            )
        )
        self.assertTrue(
            scheduler.should_commit_pulse(
                saved_exists=False,
                elapsed_ms=1106,
                total_rows=14,
                ctc_words=("stir", "in", "the", "garlic"),
                new_words=4,
                last_word_change_ms=1106,
                last_commit_ms=0,
            )
        )

    def test_left_edge_flicker_does_not_starve_pause_commit(self):
        # Regression for typical-07-incident-handoff: tail ("than", "expected") is stable from
        # 6506 ms -> 6656 ms even while clipped left edge flickers ("scheduledled" / "arrivedater").
        seq = [
            (6356, ("scheduledled", "reports", "arrived", "later", "than", "expectted")),
            (6506, ("schedueduledled", "reports", "arrived", "later", "than", "expected")),
            (6656, ("scheduledled", "reports", "arrivedater", "than", "expected")),
        ]
        last_tail = ()
        last_change = 0
        triggered_at = None
        saved_offer = "several scheduled reports arrived later than ex-"
        saved_ctc = ("several", "scheduled", "reports", "arrived", "later", "than")
        for elapsed_ms, words in seq:
            tail = words[-2:]
            if tail != last_tail:
                last_tail = tail
                last_change = elapsed_ms
            new_words = scheduler.count_uncommitted_words(saved_offer, saved_ctc, words)
            if scheduler.should_commit_pulse(
                saved_exists=True,
                elapsed_ms=elapsed_ms,
                total_rows=84,
                ctc_words=words,
                new_words=new_words,
                last_word_change_ms=last_change,
                last_commit_ms=6300,
            ):
                triggered_at = elapsed_ms
                break
        self.assertEqual(triggered_at, 6656)

    def test_single_trailing_word_commits_after_aging_on_abrupt_stop(self):
        # Regression for 10s-abrupt50ms: never commit prematurely on raw onset ("shhip" at wait=0),
        # but commit on the next pending pulse once stale (>=450 ms since commit) so abrupt stops stay fresh.
        saved_offer = "Leave the blue watering can beside the gate, and remember to close the garden."
        saved_ctc = ("can", "beside", "the", "gate", "and", "remember", "to", "close", "the", "guard")
        onset_ctc = ("side", "gate", "and", "remember", "to", "close", "the", "garden", "shhip")
        resolved_ctc = ("side", "gate", "and", "remember", "to", "close", "the", "garden", "shed")
        self.assertEqual(scheduler.count_uncommitted_words(saved_offer, saved_ctc, onset_ctc), 1)
        self.assertFalse(
            scheduler.should_commit_pulse(
                saved_exists=True,
                elapsed_ms=9206,
                total_rows=116,
                ctc_words=onset_ctc,
                new_words=1,
                last_word_change_ms=9206,
                last_commit_ms=8906,
                uncommitted_since_ms=9206,
            )
        )
        self.assertTrue(
            scheduler.should_commit_pulse(
                saved_exists=True,
                elapsed_ms=9356,
                total_rows=117,
                ctc_words=resolved_ctc,
                new_words=1,
                last_word_change_ms=9356,
                last_commit_ms=8906,
                uncommitted_since_ms=9206,
            )
        )

    def test_count_uncommitted_recovers_when_30b_dropped_or_misguessed_partial_word(self):
        # Regression for typical-16-garden: if 30B committed "...close the garden." while CTC had
        # an early partial "shhip", resolving "shhip" -> "shed" MUST be detected as 1 uncommitted word!
        self.assertEqual(
            scheduler.count_uncommitted_words(
                "Leave the blue watering can beside the gate, and remember to close the garden.",
                ("beside", "the", "gate", "and", "remember", "to", "close", "the", "garden", "shhip"),
                ("beside", "the", "gate", "and", "remember", "to", "close", "the", "garden", "shed"),
            ),
            1,
        )
        # Regression for 10s-abrupt50ms: if 30B guessed "...close the gate." from CTC's "g",
        # resolving "g" -> "garden" MUST be detected as 1 uncommitted word!
        self.assertEqual(
            scheduler.count_uncommitted_words(
                "Leave the blue watering can beside the gate, and remember to close the gate.",
                ("beside", "the", "gate", "and", "remember", "to", "close", "the", "g"),
                ("beside", "the", "gate", "and", "remember", "to", "close", "the", "garden"),
            ),
            1,
        )

    def test_single_letter_onset_does_not_trigger_premature_burst_commit(self):
        # 1-letter consonant fragment ("g") should not count toward COMMIT_WORD_BURST=3.
        self.assertFalse(
            scheduler.should_commit_pulse(
                saved_exists=True,
                elapsed_ms=8806,
                total_rows=110,
                ctc_words=("remember", "to", "close", "the", "g"),
                new_words=3,
                last_word_change_ms=8806,
                last_commit_ms=8456,
                uncommitted_since_ms=8656,
            )
        )
        # Valid 1-letter English words ("a", "i") still trigger normal 3-word burst.
        self.assertTrue(
            scheduler.should_commit_pulse(
                saved_exists=True,
                elapsed_ms=1856,
                total_rows=24,
                ctc_words=("for", "the", "weekend", "trip", "pack", "a"),
                new_words=3,
                last_word_change_ms=1856,
                last_commit_ms=1106,
                uncommitted_since_ms=1856,
            )
        )

    def test_count_uncommitted_skips_redundant_30b_ahead_commit_but_keeps_repeats(self):
        # 30B already predicted "beside the gate." when CTC only had "beside the".
        self.assertEqual(
            scheduler.count_uncommitted_words(
                "Leave the blue watering can beside the gate.",
                ("leave", "the", "blue", "watering", "can", "beside", "the"),
                ("leave", "the", "blue", "watering", "can", "beside", "the", "gate"),
            ),
            0,
        )
        # Repeated trailing phrase MUST NOT be suppressed!
        self.assertEqual(
            scheduler.count_uncommitted_words(
                "Close the gate.",
                ("close", "the", "gate"),
                ("close", "the", "gate", "close", "the", "gate"),
            ),
            3,
        )
        # Hyphenated mid-word truncation ("emerg-" -> "emergency") MUST commit!
        self.assertEqual(
            scheduler.count_uncommitted_words(
                "I suggested putting the emerg-",
                ("i", "suggested", "putting", "the", "emerging"),
                ("i", "suggested", "putting", "the", "emergency"),
            ),
            1,
        )

    def test_asr_overlap_rows_and_ctc_warmup_drop_avoid_edge_artifacts(self):
        # Regression for typical-04-recipe ("quicklyly"), typical-07 ("exted"), typical-10 ("The Rund"):
        # 32 overlap rows gives Conformer+CTC >=44 rows without inflating long-clip encode latency,
        # while dropping the first 20 unconditioned warmup rows trims clipped left-edge garbage.
        self.assertEqual(scheduler.asr_overlap_rows(61), 32)
        self.assertEqual(scheduler.asr_overlap_rows(225), 32)
        self.assertEqual(scheduler.ctc_warmup_drop_rows(skip_rows=0, overlap_rows=0), 0)
        self.assertEqual(scheduler.ctc_warmup_drop_rows(skip_rows=29, overlap_rows=32), 20)

    def test_pulse_step_avoids_dead_100ms_pulses_on_fresh_commits(self):
        # Idle -> 250 ms; uncommitted on fresh commit (250 ms past commit) -> 150 ms;
        # uncommitted on stale commit (>=350 ms past commit) -> 100 ms.
        self.assertEqual(
            scheduler.pulse_step_ms(saved_exists=True, has_uncommitted=False, last_pulse_ms=7856, last_commit_ms=7606),
            250,
        )
        self.assertEqual(
            scheduler.pulse_step_ms(saved_exists=True, has_uncommitted=True, last_pulse_ms=7856, last_commit_ms=7606),
            150,
        )
        self.assertEqual(
            scheduler.pulse_step_ms(saved_exists=True, has_uncommitted=True, last_pulse_ms=9356, last_commit_ms=8856),
            100,
        )


    def test_finish_line_check_guards_refresh_and_bounds_decode_grace(self):
        stop_raised = False

        def check(*_args, **_kwargs):
            if stop_raised:
                raise scoring.Interrupted

        # Refresh commit (template == 0) must keep original unguarded preemption check!
        k_ref, d_ref = scoring.make_finish_line_check(check, final=False, template=0, matched=10, offered=10)
        self.assertIs(k_ref, check)
        self.assertIs(d_ref, check)

        # Large early divergence (matched < offered - 4) must keep original preemption check!
        k_div, d_div = scoring.make_finish_line_check(check, final=False, template=8, matched=5, offered=12)
        self.assertIs(k_div, check)
        self.assertIs(d_div, check)

        # Non-refresh trailing commit (template > 0, matched >= offered - 4): keep_check is None,
        # decode_check allows up to max_grace_rounds after stop_event, then raises Interrupted!
        k_ok, d_ok = scoring.make_finish_line_check(
            check, final=False, template=8, matched=10, offered=12, max_grace_rounds=6
        )
        self.assertIsNone(k_ok)
        # Before Stop/Cancel: unlimited calls succeed without consuming grace budget.
        for _ in range(10):
            d_ok()
        # After Stop/Cancel: 6 grace verify rounds pass, 7th aborts with Interrupted!
        stop_raised = True
        for _ in range(6):
            d_ok()
        with self.assertRaises(scoring.Interrupted):
            d_ok()

    def test_long_clip_template_cutoff_avoids_frozen_template_blindness(self):
        # Regression for 173.wav ("...then suddenly Bertram stirred."): >=12 s clips and refreshes
        # must set template=0 so the 8 post-audio template rows always attend to final Stop audio.
        self.assertEqual(scheduler.commit_template_len(refresh=False, elapsed_ms=9500, template_len=8), 8)
        self.assertEqual(scheduler.commit_template_len(refresh=True, elapsed_ms=9500, template_len=8), 0)
        self.assertEqual(scheduler.commit_template_len(refresh=False, elapsed_ms=12000, template_len=8), 0)
        self.assertEqual(scheduler.commit_template_len(refresh=False, elapsed_ms=33300, template_len=8), 0)

    def test_shattered_bridge_capture_triggers_only_on_long_early_rewinds(self):
        class _FakeHidden:
            def __init__(self, rows: int):
                self.shape = (1, rows, 16)

        intact = scoring.Bridge(matched=75, template=0, pairs=[], hidden=_FakeHidden(74))
        mild = scoring.Bridge(matched=103, template=0, pairs=[], hidden=_FakeHidden(102))
        mid_long = scoring.Bridge(matched=55, template=0, pairs=[], hidden=_FakeHidden(54))
        catastrophic = scoring.Bridge(matched=12, template=0, pairs=[], hidden=_FakeHidden(11))
        # Active commit (>=8 s, offer >28): >20 unbridged tokens triggers sync capture
        # (catches 175.wav 55/107, 179.wav 12/95, and 11-15 s early-edit shatters like
        # 2902-9008-0013.wav 4/40), while <=20 skips (167.wav 103/122 = 19 unbridged tokens).
        self.assertTrue(scheduler.needs_bridge_capture(catastrophic, offer_len=64, elapsed_ms=18000, idle=False))
        self.assertTrue(scheduler.needs_bridge_capture(mid_long, offer_len=107, elapsed_ms=34000, idle=False))
        self.assertTrue(scheduler.needs_bridge_capture(None, offer_len=64, elapsed_ms=18000, idle=False))
        self.assertTrue(scheduler.needs_bridge_capture(catastrophic, offer_len=40, elapsed_ms=11500, idle=False))
        self.assertFalse(scheduler.needs_bridge_capture(mild, offer_len=122, elapsed_ms=26000, idle=False))
        self.assertFalse(scheduler.needs_bridge_capture(catastrophic, offer_len=40, elapsed_ms=7000, idle=False))
        self.assertFalse(scheduler.needs_bridge_capture(catastrophic, offer_len=28, elapsed_ms=18000, idle=False))
        # Idle pulse: milder shatter (>12 unbridged tokens) also repairs lazily on both short
        # (>14 tokens) and long clips; intact bridge skips.
        self.assertTrue(scheduler.needs_bridge_capture(mild, offer_len=122, elapsed_ms=26000, idle=True))
        short_shattered = scoring.Bridge(matched=5, template=8, pairs=[], hidden=_FakeHidden(12))
        self.assertTrue(scheduler.needs_bridge_capture(short_shattered, offer_len=24, elapsed_ms=8000, idle=True))
        self.assertFalse(scheduler.needs_bridge_capture(short_shattered, offer_len=24, elapsed_ms=8000, idle=False))
        self.assertFalse(scheduler.needs_bridge_capture(intact, offer_len=80, elapsed_ms=18000, idle=True))

    def test_selective_pause_confirmation_and_unwindowed_commit_rules(self):
        # Unwindowed recording commits apply on refreshes and <=16 s retained prefixes (<=192 rows).
        self.assertTrue(scheduler.should_use_unwindowed_commit(refresh=False, retained_rows=0))
        self.assertTrue(scheduler.should_use_unwindowed_commit(refresh=False, retained_rows=192))
        self.assertFalse(scheduler.should_use_unwindowed_commit(refresh=False, retained_rows=193))
        self.assertTrue(scheduler.should_use_unwindowed_commit(refresh=True, retained_rows=320))

        # First idle pulse after an unconfirmed <16 s commit runs at 200 ms, then relaxes to 250 ms.
        self.assertEqual(
            scheduler.pulse_step_ms(
                saved_exists=True,
                has_uncommitted=False,
                last_pulse_ms=8680,
                last_commit_ms=8680,
                needs_confirm=True,
            ),
            200,
        )
        self.assertEqual(
            scheduler.pulse_step_ms(
                saved_exists=True,
                has_uncommitted=False,
                last_pulse_ms=8880,
                last_commit_ms=8680,
                needs_confirm=False,
            ),
            250,
        )

        # Selective pause-confirmation commit: skips when CTC already accepts (0 extra GPU work),
        # fires >=200 ms into silence on <16 s clips and >=450 ms on >=16 s clips (skipping short
        # mid-passage breaths), and stops once confirmed or capped at 2 attempts.
        self.assertFalse(
            scheduler.should_confirm_pause_commit(
                saved_partial=False,
                confirmed_30b=False,
                confirm_attempts=0,
                has_uncommitted=False,
                elapsed_ms=8880,
                last_commit_ms=8680,
                align_accepted=True,
            )
        )
        self.assertTrue(
            scheduler.should_confirm_pause_commit(
                saved_partial=False,
                confirmed_30b=False,
                confirm_attempts=0,
                has_uncommitted=False,
                elapsed_ms=8880,
                last_commit_ms=8680,
                align_accepted=False,
            )
        )
        self.assertFalse(
            scheduler.should_confirm_pause_commit(
                saved_partial=False,
                confirmed_30b=False,
                confirm_attempts=0,
                has_uncommitted=False,
                elapsed_ms=8830,
                last_commit_ms=8680,
                align_accepted=False,
            )
        )
        # Long (>=16 s) utterances require >=450 ms pause before confirming.
        self.assertFalse(
            scheduler.should_confirm_pause_commit(
                saved_partial=False,
                confirmed_30b=False,
                confirm_attempts=0,
                has_uncommitted=False,
                elapsed_ms=20250,
                last_commit_ms=20000,
                align_accepted=False,
            )
        )
        self.assertTrue(
            scheduler.should_confirm_pause_commit(
                saved_partial=False,
                confirmed_30b=False,
                confirm_attempts=0,
                has_uncommitted=False,
                elapsed_ms=20450,
                last_commit_ms=20000,
                align_accepted=False,
            )
        )
        self.assertFalse(
            scheduler.should_confirm_pause_commit(
                saved_partial=False,
                confirmed_30b=True,
                confirm_attempts=1,
                has_uncommitted=False,
                elapsed_ms=9130,
                last_commit_ms=8880,
                align_accepted=False,
            )
        )
        self.assertFalse(
            scheduler.should_confirm_pause_commit(
                saved_partial=False,
                confirmed_30b=False,
                confirm_attempts=2,
                has_uncommitted=False,
                elapsed_ms=9380,
                last_commit_ms=9130,
                align_accepted=False,
            )
        )

    def test_windowed_ctc_too_short_and_stop_keep_tail_preserve_long_bridge(self):
        # Regression: a 1-word windowed CTC output at Stop on a 30 s clip must not report
        # match_ratio=0.0 and discard a 100-token Bridge.
        res_win = ctc.align_span(
            "One two three four five six seven eight nine ten.",
            "ten.",
            full_window=False,
        )
        self.assertFalse(res_win.accepted)
        self.assertEqual(res_win.reason, "too_short")
        self.assertEqual(res_win.match_ratio, 0.85)
        self.assertEqual(
            scheduler.stop_bridge_keep_tail(offer_len=100, alignment=res_win, windowed=True),
            4,
        )

        # Even on a windowed acoustic_revision, Stop keep_tail is capped at 24 tokens (~6 s).
        low_ratio = ctc.SpanAlignment(False, "acoustic_revision", ("a", "b"), match_ratio=0.10)
        self.assertEqual(
            scheduler.stop_bridge_keep_tail(offer_len=100, alignment=low_ratio, windowed=True),
            24,
        )
        # Full-window mismatch can still rewind across the full short utterance.
        res_full = ctc.align_span("Hello world.", "world.", full_window=True)
        self.assertEqual(res_full.match_ratio, 0.0)
        self.assertEqual(
            scheduler.stop_bridge_keep_tail(offer_len=12, alignment=res_full, windowed=False),
            12,
        )


if __name__ == "__main__":
    unittest.main()
