import ctypes
import errno
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import board_smoke as smoke


class SmokeTests(unittest.TestCase):
    def test_zero_count_uses_null_pointers(self):
        fixture = smoke.Fixture("empty", 0, b"", b"", b"", b"")
        with patch.object(smoke.fcntl, "ioctl") as ioctl:
            self.assertEqual(smoke.run_on_device(4, fixture), b"")
        ioctl.assert_called_once_with(4, smoke.RUN_IOCTL, bytearray(48))

    def test_abi_and_masks(self):
        fixture = smoke.Fixture("bus_one", 1, b"p", b"c", b"b", b"\x00\x01")

        def simulate(fd, command, request):
            self.assertEqual(fd, 4)
            self.assertEqual(command, 0xc0305900)
            p, c, b, out, count, *status = smoke.REQUEST.unpack(request)
            self.assertEqual((ctypes.string_at(p, 1), ctypes.string_at(c, 1),
                              ctypes.string_at(b, 1)), (b"p", b"c", b"b"))
            self.assertEqual((count, status), (1, [0, 0, 0]))
            ctypes.memmove(out, fixture.expected, len(fixture.expected))

        with patch.object(smoke.fcntl, "ioctl", simulate):
            self.assertEqual(smoke.run_on_device(4, fixture), fixture.expected)

    def test_timeout_reports_stage(self):
        fixture = smoke.Fixture("bus_one", 1, b"p", b"c", b"b", b"\x01")

        def simulate(fd, command, request):
            fields = smoke.REQUEST.unpack(request)
            request[:] = smoke.REQUEST.pack(*fields[:5], -errno.ETIMEDOUT, 2, 0)

        with patch.object(smoke.fcntl, "ioctl", simulate):
            with self.assertRaisesRegex(RuntimeError, "GEMM: .*power cycle"):
                smoke.run_on_device(4, fixture)

    def test_first_mismatch_has_detection_y_x(self):
        expected = bytes(2 * smoke.MASK_BYTES)
        actual = bytearray(expected)
        actual[smoke.MASK_BYTES + 2 * smoke.CANVAS + 3] = 1
        with self.assertRaisesRegex(ValueError, r"detection=1, y=2, x=3"):
            smoke.compare_masks(actual, expected)

    def test_multi_detection_requires_success_at_one(self):
        with tempfile.TemporaryDirectory() as temp:
            vectors = Path(temp)
            (vectors / "manifest.tsv").write_text("bus\t5\nbus_one\t1\nempty\t0\n")
            for name, count in smoke.CASES[:2]:
                folder = vectors / name
                folder.mkdir()
                (folder / "prototypes.f32").write_bytes(bytes(32 * 80 * 80 * 4))
                (folder / "coefficients.f32").write_bytes(bytes(128 * count))
                (folder / "boxes.f32").write_bytes(bytes(16 * count))
                (folder / "masks.u8").write_bytes(
                    b"\x01" + bytes(smoke.MASK_BYTES - 1) if count else b""
                )

            seen = []

            def wrong_bus(fixture):
                seen.append(fixture.count)
                return bytes(len(fixture.expected))

            with redirect_stdout(StringIO()):
                with self.assertRaisesRegex(RuntimeError, "bus_one K=1: first mismatch"):
                    smoke.run_cases(vectors, wrong_bus)
            self.assertEqual(seen, [0, 1])


if __name__ == "__main__":
    unittest.main()
