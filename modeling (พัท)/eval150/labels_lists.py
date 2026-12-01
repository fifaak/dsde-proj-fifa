"""Labels for eval150 as id lists per sheet (everything not listed is L = light). Run by score.py."""
H, B, O, U = set(), set(), set(), set()
def sheet(h="", b="", o="", u=""):
    for s, t in ((H, h), (B, b), (O, o), (U, u)):
        s.update(int(x) for x in t.split())
# sheet 1 (1-25)
sheet(h="3 4 9 13 16 23 25", o="22", u="6 7 8 12 14 18 21 24")
# sheet 2 (26-50)
sheet(h="26 30 31 32 33 34 43 45 50", b="37 42", o="41", u="28 29 36 38 40 44 46 47 49")
# sheet 3 (51-75)
sheet(h="54 56 57 63 64 67 68 69 70 72 74 75", b="62", o="53 58", u="52 59 61 71 73")
# sheet 4 (76-100)
sheet(h="79 83 85 87 92 97 100", u="76 82 84 88 89 91 95 96")
# sheet 5 (101-125)
sheet(h="102 103 108 112 117 120 121", b="118", o="104 106 115", u="105 107 110 111 113 119 122 124 125")
# sheet 6 (126-150)
sheet(h="127 129 130 134 135 140 141 142 146", o="133 145", u="128 136 137 139 143 147 148 150 138 149")
