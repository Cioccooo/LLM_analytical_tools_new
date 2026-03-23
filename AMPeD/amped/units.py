"""Utility file. The only thing used in amped from this file is parse_quantity."""

from fractions import Fraction
import re
import unittest
from copy import deepcopy

if hasattr(str, 'removeprefix'):
    def removeprefix(string, prefix):
        return string.removeprefix(prefix)
else:
    def removeprefix(string, prefix):
        return string[len(prefix):]


def split_two(s: str, delim: str) -> tuple:
    ss = s.split(delim, maxsplit=2)
    if len(ss) == 1:
        ss.append("")
    return tuple(ss)


class Quantity_(object):
    __BASE_UNITS__ = [
        "B",  # for Bytes
        "b",  # for bits
        "s",  # for seconds
        "events"
    ]
    __COMPOUND_UNITS__ = {
        "Hz": ("", "s"),  # for Hertz
        "hz": ("", "s"),  # for hertz
        "Bps": ("B", "s"),  # for Bytes-per-second
        "bps": ("b", "s"),  # for bits-per-second
    }
    __SI_UNITS__ = {
        # order matters !!! 'Ki' before 'K'
        "Ki": 1024,
        "Mi": 1024 ** 2,
        "Gi": 1024 ** 3,
        "Ti": 1024 ** 4,
        "Pi": 1024 ** 5,
        "Ei": 1024 ** 6,
        # now the other ones ...
        "a": Fraction(1, 1000000000000000000),
        "f": Fraction(1, 1000000000000000),
        "p": Fraction(1, 1000000000000),
        "n": Fraction(1, 1000000000),
        "u": Fraction(1, 1000000),
        "m": Fraction(1, 1000),
        "k": 1000,
        "K": 1000,
        "M": 1000 ** 2,
        "G": 1000 ** 3,
        "T": 1000 ** 4,
        "P": 1000 ** 5,
        "E": 1000 ** 6
    }
    __UNIT_RE__ = re.compile(r"^([+\-]?(?:0|[1-9]\d*)(?:\.\d*)?(?:[eE][+\-]?\d+)?)\s*([/\-a-zA-Z]+)$")

    @classmethod
    def _parse_value_unit(cls, value: str):
        m = re.match(cls.__UNIT_RE__, value)
        if m is None:
            raise ValueError(f"The quantity '{value}' could not be parsed correctly!")
        return m.groups()

    @classmethod
    def _remove_prefix(cls, unit: str) -> tuple:
        for prefix, mult in cls.__SI_UNITS__.items():
            if unit.startswith(prefix):
                multiplier = Fraction(mult)
                unit = removeprefix(unit, prefix)
                return multiplier, unit
        return Fraction(1), unit

    @classmethod
    def _remove_prefixes(cls, units: set) -> tuple:
        mult = Fraction(1)
        u = set()
        for x in units:
            if x == '':
                continue
            m, y = cls._remove_prefix(x)
            mult *= m
            u.add(y)
        return mult, u

    @classmethod
    def _split_units(cls, s: tuple) -> tuple:
        ss = (s[0], '') if len(s) == 1 else s
        num, denom = (x.split('-') for x in ss)
        num_mult, num_unit = cls._remove_prefixes(num)  # type: ignore
        denom_mult, denom_unit = cls._remove_prefixes(denom)  # type: ignore
        multiplier = (num_mult / denom_mult)
        return multiplier, cls._simplify_unit((num_unit, denom_unit))

    @classmethod
    def _get_compounds(cls, unit: tuple) -> tuple:
        num, denom = unit
        for n, d in [[num, denom],
                     [denom, num]]:
            for x in list(n):
                if x in cls.__COMPOUND_UNITS__:
                    n.discard(x)
                    t, b = cls.__COMPOUND_UNITS__[x]
                    if t != '':
                        n.add(t)
                    if b != '':
                        d.add(b)
        return num, denom

    @classmethod
    def _simplify_unit(cls, unit: tuple) -> tuple:
        unit = cls._get_compounds(unit)
        num, denom = unit
        overlap = set.intersection(num, denom)
        for x in overlap:
            num.discard(x)
            denom.discard(x)
        return num, denom

    @classmethod
    def _parse_unit(cls, unit):
        if isinstance(unit, str):
            unit = split_two(unit, '/')
            return cls._split_units(unit)
        else:
            unit = deepcopy(unit)
            return Fraction(1), cls._simplify_unit(unit)

    @staticmethod
    def _combine_units(x: tuple, y: tuple):
        return tuple(a.union(b) for (a, b) in zip(x, y))

    # class members :
    _value: Fraction
    _unit: tuple

    def __init__(self, value, unit=None):
        if isinstance(value, int) or isinstance(value, float) or isinstance(value, str) and value.replace('.', '', 1).isdigit():
            self._value = Fraction(value)
            self._unit = ("", "")
            return

        if isinstance(value, str):
            value, unit = self._parse_value_unit(value)
        value = Fraction(value)
        multiplier, unit = self._parse_unit(unit)
        self._value = value * multiplier
        self._unit = unit

    @property
    def unit(self) -> str:
        num, denom = self._unit
        unit_str = "-".join(num)
        if denom:
            unit_str += "/" + "-".join(denom)
        return unit_str

    @property
    def value(self) -> float:
        return float(self._value)

    # @classmethod
    # def _value_to_best_SI(cls, value):
    #     num = value.numerator
    #     denom = value.denominator
    #     for prefix, mult in cls.__SI_UNITS__.items():
    #         pass

    def __str__(self) -> str:
        return '%s %s' % (self.value, self.unit)

    def has_unit(self, unit: str) -> bool:
        _, punit = self._parse_unit(unit)
        ret = any(punit[i] == self._unit[i] for i in range(2))
        return ret

    def is_unit(self, unit: str = "") -> bool:
        _, punit = self._parse_unit(unit)
        ret = all(punit[i] == self._unit[i] for i in range(2))
        return ret

    def __eq__(self, other) -> bool:
        if not isinstance(other, Quantity_):
            return self == Quantity_(other)
        assert self._unit == other._unit
        # note: we convert Fraction to float to avoid weird "147/100" notations
        return self._value == other._value

    def __lt__(self, other) -> bool:
        if not isinstance(other, Quantity_):
            return self == Quantity_(other)
        assert self._unit == other._unit
        return self._value <= other._value

    def __le__(self, other) -> bool:
        if not isinstance(other, Quantity_):
            return self == Quantity_(other)
        assert self._unit == other._unit
        return self._value < other._value

    def __gt__(self, other) -> bool:
        if not isinstance(other, Quantity_):
            return self == Quantity_(other)
        assert self._unit == other._unit
        return self._value > other._value

    def __ge__(self, other) -> bool:
        if not isinstance(other, Quantity_):
            return self == Quantity_(other)
        assert self._unit == other._unit
        return self._value >= other._value

    def __add__(self, other):
        if other is None:
            return self

        if not isinstance(other, Quantity_):
            other = Quantity_(other)

        assert self._unit == other._unit
        return Quantity_(self._value + other._value, self._unit)

    def __sub__(self, other):
        if other is None:
            return self

        if not isinstance(other, Quantity_):
            other = Quantity_(other)

        assert self._unit == other._unit
        return Quantity_(self._value - other._value, self._unit)

    def __mul__(self, other):
        if isinstance(other, (int, float)):
            return Quantity_((self._value * other), self._unit)
        else:
            if not isinstance(other, Quantity_):
                other = Quantity_(other)

            return Quantity_(
                (self._value * other._value),
                Quantity_._combine_units(self._unit, other._unit)
            )

    def __truediv__(self, other):
        if isinstance(other, (int, float)):
            return Quantity_((self._value / other), self._unit)
        else:
            if not isinstance(other, Quantity_):
                other = Quantity_(other)

            return Quantity_(
                (self._value / other._value),
                # swap num,denom for div
                Quantity_._combine_units(self._unit, other._unit[::-1])
            )

    def __rtruediv__(self, other):
        if isinstance(other, (int, float)):
            return Quantity_((other / self._value), self._unit[::-1])
        else:
            if not isinstance(other, Quantity_):
                other = Quantity_(other)
            return other.__truediv__(self)

    __radd__ = __add__
    __rmul__ = __mul__


def Quantity(something, *, unit=None):
    if isinstance(something, Quantity_) or something is None:
        return something
    else:
        return Quantity_(something, unit=unit)


def parse_quantity(quantity: str | int | float) -> float | str:
    if isinstance(quantity, str) and quantity.startswith("TSMC"):
        return quantity
    value = Quantity(quantity).value
    if value % 1 == 0:  # is a whole number
        return int(value)
    return value


class TestUnit(unittest.TestCase):
    def test_unit_basic(self):
        unit = Quantity("5.5 Gb/s")
        self.assertTrue(unit.is_unit("Gb/s"))
        self.assertTrue(unit.has_unit("Gb/s"))
        self.assertTrue(unit.has_unit("b"))
        self.assertFalse(unit.has_unit("s"))
        self.assertFalse(unit.is_unit("s"))

    def test_unit_simplify(self):
        unit = Quantity("1 Gb/b-s")
        self.assertTrue(unit.is_unit("/s"))

    def test_unit_add(self):
        a = Quantity("5 B")
        b = Quantity("42 B")
        c = a + b
        self.assertEqual(c, Quantity("47 B"))

    def test_unit_sub(self):
        a = Quantity("55 B")
        b = Quantity("44 B")
        c = a - b
        self.assertEqual(c, Quantity("11 B"))

    def test_unit_mul(self):
        a = Quantity("5 B")
        b = a * 3
        self.assertEqual(b, Quantity("15 B"))
        c = 3 * a
        self.assertEqual(c, Quantity("15 B"))

    def test_unit_mul2(self):
        a = Quantity("5 B")
        b = Quantity("3 B")
        c = a * b
        self.assertEqual(c, Quantity("15 B"))

    def test_unit_mul3(self):
        a = Quantity("5 B")
        b = Quantity("3 s")
        c = a * b
        self.assertEqual(c, Quantity("15 B-s"))

    def test_unit_mul4(self):
        a = Quantity("5 Gb/s")
        b = Quantity("3 s")
        c = a * b
        self.assertEqual(c, Quantity("15 Gb"))

    def test_unit_div(self):
        a = Quantity("15 B")
        b = a / 3
        self.assertEqual(b, Quantity("5 B"))
        c = 30 / a
        self.assertEqual(c, Quantity("2 /B"))

    def test_unit_div2(self):
        a = Quantity("15 B-s")
        b = Quantity("3 B")
        c = a / b
        self.assertEqual(c, Quantity("5 s"))

    def test_cmp(self):
        self.assertRaises(AssertionError, lambda: Quantity("5 B") > Quantity("3 s"))
        self.assertTrue(Quantity("5 s") > Quantity("3 s"))
        self.assertTrue(Quantity("5 s") == Quantity("5 s"))
        self.assertFalse(Quantity("5 s") != Quantity("5 s"))
        self.assertTrue(Quantity("5 s") >= Quantity("3 s"))
        self.assertFalse(Quantity("5 s") < Quantity("3 s"))
        self.assertFalse(Quantity("5 s") <= Quantity("3 s"))

    def test_compounds(self):
        a = Quantity("50 Hz")
        self.assertEqual(a, Quantity("50 /s"))
        b = Quantity("512 bps")
        self.assertEqual(b, Quantity("512 b/s"))

    def test_compounds2(self):
        a = Quantity("50 KHz")
        self.assertEqual(a, Quantity("50000 /s"))
        self.assertEqual(a, Quantity("50 /ms"))
        b = Quantity("512 Mbps")
        self.assertEqual(b, Quantity("512 Mb/s"))
        self.assertEqual(b, Quantity("0.5e6 Kib/s"))


def size_in_bytes(size):
    size = Quantity(size)
    assert size.is_unit("B")
    val = size.value
    assert int(val) == float(val)
    return int(val)


def cycles_to_time(cycles, clock):
    return cycles / Quantity(clock)


if __name__ == "__main__":
    unittest.main()
