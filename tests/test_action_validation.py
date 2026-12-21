"""Client-compatible action slices. No model or GPU required."""
import unittest

from sash.protocol.action_validation import parse_output, split_scroll, validate_action_reply
from sash.special_tokens import ACTION_END, ACTION_SEP, ACTION_START, IM_END


def reply(header, keys):
    return ACTION_START + ACTION_SEP.join([header, *keys]) + ACTION_END


class ActionSliceTests(unittest.TestCase):
    def test_short_reply_keeps_motion_in_missing_keyboard_slices(self):
        raw = reply("100 -5 -3", ["W Shift", "LB"])
        _, actions = parse_output(raw)
        self.assertEqual(actions, [
            ((17, -1, -2), ["w", "shift"]), ((17, -1, -1), ["LMB"]),
            ((17, -1, 0), []), ((17, -1, 0), []), ((16, -1, 0), []), ((16, 0, 0), []),
        ])
        validate_action_reply(raw + IM_END)

    def test_signed_remainders_and_empty_slices(self):
        _, actions = parse_output(reply("-1 +7 5", [""] * 6))
        self.assertEqual([mouse for mouse, _ in actions], [
            (-1, 2, 1), (0, 1, 1), (0, 1, 1), (0, 1, 1), (0, 1, 1), (0, 1, 0),
        ])
        self.assertEqual(split_scroll(wheel=-5, chunk_count=2), [-3, -2])

    def test_all_lengths_conserve_totals(self):
        for n in range(1, 7):
            for dx, dy, wheel in [(0, 0, 0), (1, -1, 1), (-13, 5, -8), (10000, -10000, 120)]:
                with self.subTest(n=n, dx=dx, dy=dy, wheel=wheel):
                    _, actions = parse_output(reply(f"{dx} {dy} {wheel}", ["W"] * n))
                    self.assertEqual(len(actions), 6)
                    totals = tuple(map(sum, zip(*(mouse for mouse, _ in actions))))
                    self.assertEqual(totals, (dx, dy, wheel))
                    self.assertTrue(all(mouse[2] == 0 and not keys for mouse, keys in actions[n:]))

    def test_limits_and_envelope_are_still_enforced(self):
        for raw in (reply("0 0 0", []), reply("0 0 0", [""] * 7), reply("0 0 0", ["???"]),
                    reply("-10001 0 0", [""]), reply("0 0 121", [""]), reply("1.5 0 0", [""])):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                parse_output(raw)
        with self.assertRaises(ValueError):
            parse_output(reply("5 0 0", [""]), max_mouse_delta=4)
