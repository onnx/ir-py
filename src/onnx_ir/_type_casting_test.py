# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0
import unittest

import numpy as np
import parameterized

from onnx_ir import _type_casting


class TypeCastingTest(unittest.TestCase):
    @parameterized.parameterized.expand(
        [
            ("signed", np.int8),
            ("unsigned", np.uint8),
        ]
    )
    def test_pack_4bitx2_even_sized_array(self, _: str, dtype):
        array = np.array([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=dtype)
        expected = np.array([0x21, 0x43, 0x65, 0x87], dtype=np.uint8)
        actual = _type_casting.pack_4bitx2(array)
        np.testing.assert_array_equal(actual, expected)

    @parameterized.parameterized.expand(
        [
            ("signed", np.int8),
            ("unsigned", np.uint8),
        ]
    )
    def test_pack_4bitx2_odd_sized_array(self, _: str, dtype):
        array = np.array([1, 2, 3, 4, 5], dtype=dtype)
        expected = np.array([0x21, 0x43, 0x5], dtype=np.uint8)
        actual = _type_casting.pack_4bitx2(array)
        np.testing.assert_array_equal(actual, expected)

    @parameterized.parameterized.expand(
        [
            ("signed", np.int8),
            ("unsigned", np.uint8),
        ]
    )
    def test_pack_4bitx2_packs_in_c_order(self, _: str, dtype):
        values = np.arange(0x71, 0x79, dtype=dtype)
        scalar = values[:1].reshape(())
        scalar.setflags(write=False)
        for array, expected in (
            (values[:5].reshape(1, 1, 5), [0x21, 0x43, 0x05]),
            (values.reshape(4, 2).T, [0x31, 0x75, 0x42, 0x86]),
            (values[:6].reshape(3, 2).T, [0x31, 0x25, 0x64]),
            (scalar, [0x01]),
        ):
            with self.subTest(shape=array.shape):
                original = array.copy()
                actual = _type_casting.pack_4bitx2(array)
                np.testing.assert_array_equal(actual, np.array(expected, dtype=np.uint8))
                np.testing.assert_array_equal(array, original)

    def test_pack_6bit_uses_lsb_first_bit_order(self):
        expected = np.array([0x81, 0x30, 0x10], dtype=np.uint8)
        for dtype in (np.uint8, np.uint16):
            with self.subTest(dtype=dtype):
                array = np.array([1, 2, 3, 4], dtype=dtype)
                np.testing.assert_array_equal(_type_casting.pack_6bit(array), expected)

    def test_pack_unpack_6bit_round_trip_with_padding(self):
        for dtype in (np.uint8, np.uint16):
            for size in range(8):
                with self.subTest(dtype=dtype, size=size):
                    array = np.arange(size, dtype=dtype)
                    packed = _type_casting.pack_6bit(array)
                    self.assertEqual(packed.size, (size * 6 + 7) // 8)
                    np.testing.assert_array_equal(
                        _type_casting.unpack_6bit(packed, [size]), array
                    )

    def test_unpack_6bit_raises_for_truncated_data(self):
        with self.assertRaisesRegex(ValueError, "too small"):
            _type_casting.unpack_6bit(np.array([0, 0], dtype=np.uint8), [4])

    def test_pack_6bit_rejects_noncanonical_values(self):
        for dtype in (np.uint8, np.uint16):
            with (
                self.subTest(dtype=dtype),
                self.assertRaisesRegex(ValueError, r"range \[0, 63\]"),
            ):
                _type_casting.pack_6bit(np.array([64], dtype=dtype))

    def test_unpack_6bit_rejects_trailing_bytes(self):
        with self.assertRaisesRegex(ValueError, "too large"):
            _type_casting.unpack_6bit(np.array([0, 0], dtype=np.uint8), [1])

    def test_unpack_6bit_rejects_nonzero_padding_bits(self):
        for size, invalid_last_byte in [(1, 0x40), (2, 0x10), (3, 0x04)]:
            with self.subTest(size=size):
                packed = np.zeros((size * 6 + 7) // 8, dtype=np.uint8)
                packed[-1] = invalid_last_byte
                with self.assertRaisesRegex(ValueError, "nonzero padding bits"):
                    _type_casting.unpack_6bit(packed, [size])


if __name__ == "__main__":
    unittest.main(verbosity=2)
