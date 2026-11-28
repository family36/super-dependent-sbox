"""Compare the S-box tables used in sbox_table.py with the primary sources in problems/papers/.

Primary values are parsed mechanically from the PDF text extracts (no hand copying):
  PRESENT  (Bogdanov et al., CHES 2007, Sect. 3 'sBoxlayer' table)
  GIFT     (Banik et al., ePrint 2017/622, Table 3)
  SKINNY S4 (Beierle et al., ePrint 2016/660, Table 2), SKINNY S8 (same, Appendix A, C array)
  Midori Sb0, Sb1 (Banik et al., ePrint 2015/1142, Table 4)
  Ascon    (NIST SP 800-232, Table 6)
  AES      (FIPS 197 upd1, Table 4)
Each parsed table is checked to be a permutation of the right size before comparison.
Writes the verdict per S-box to sboxes_primary_check.json.
"""
import json
import os
import re

P = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "papers")


def text(name):
    with open(os.path.join(P, name + ".txt"), encoding="utf-8") as f:
        return f.read()


def after(t, anchor, nth=1):
    i = -1
    for _ in range(nth):
        i = t.index(anchor, i + 1)
    return t[i + len(anchor):]


def hex_tokens(s, count, width):
    """First `count` tokens consisting of exactly `width`... up to 2 hex digits, skipping header rows."""
    out = []
    for tok in re.findall(r"[0-9a-fA-F]+", s):
        out.append(int(tok, 16))
        if len(out) == count:
            break
    return out


def row_after_label(t, label_regex, count):
    m = re.search(label_regex, t)
    rest = t[m.end():]
    toks = re.findall(r"\b[0-9a-fA-F]{1,2}\b", rest)
    return [int(x, 16) for x in toks[:count]]


def parse_all():
    res = {}
    t = text("Bogdanov-et-al_2007_PRESENT_CHES2007")
    res["PRESENT"] = ("Bogdanov et al. CHES 2007, sBoxLayer table", row_after_label(t, r"S\[x\]", 16))
    t = text("Banik-et-al_2017_GIFT_eprint2017-622")
    res["GIFT"] = ("Banik et al. ePrint 2017/622, Table 3", row_after_label(t, r"GS\(x\)", 16))
    t = text("Beierle-et-al_2016_SKINNY_eprint2016-660")
    res["SKINNY_64_S4"] = ("Beierle et al. ePrint 2016/660, Table 2", row_after_label(t, r"S4\[x\]", 16))
    s8 = after(t, "uint8_t\nS8 [256] = {").split("};")[0]
    # the text extraction sometimes splits a literal ("0 xff"), so allow whitespace inside "0x"
    res["SKINNY_128_S8"] = ("Beierle et al. ePrint 2016/660, Appendix A",
                            [int(x, 16) for x in re.findall(r"0\s*x\s*([0-9a-fA-F]{2})", s8)])
    t = text("Banik-et-al_2015_Midori_eprint2015-1142")
    res["Midori_Sb0"] = ("Banik et al. ePrint 2015/1142, Table 4", row_after_label(t, r"Sb0\[x\]", 16))
    res["Midori_Sb1"] = ("Banik et al. ePrint 2015/1142, Table 4", row_after_label(t, r"Sb1\[x\]", 16))
    t = text("NIST_2025_SP800-232_Ascon")
    body = after(t, "Table 6. Lookup table representation of SBOX", 2)
    vals = []
    for m in re.finditer(r"SBOX\(\S*\)\s+((?:[0-9a-f]{1,2}\s+){16})", body):
        vals += [int(x, 16) for x in m.group(1).split()]
        if len(vals) == 32:
            break
    res["Ascon"] = ("NIST SP 800-232, Table 6", vals)
    t = text("NIST_2023_FIPS197-upd1_AES")
    body = after(t, "Table 4. SBOX(): substitution values for the byte xy (in hexadecimal format)")
    toks = [int(x, 16) for x in re.findall(r"\b[0-9a-f]{2}\b", body)[:256]]
    # The PDF text of Table 4 comes out column by column (entry for x = row, y = column at index 16*y + x).
    # FIPS 197 Sect. 5.1.1 example: row '5', column '3' gives {ed}, i.e. SBOX(0x53) = 0xed.
    assert toks[16 * 3 + 5] == 0xED, "unexpected layout of FIPS 197 Table 4 in the text extract"
    aes = [toks[16 * (x & 15) + (x >> 4)] for x in range(256)]
    assert aes[0x53] == 0xED
    res["AES"] = ("FIPS 197 (2023 update), Table 4 (column-major in the text extract; checked by the Sect. 5.1.1 example)", aes)
    return res


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    used = {}
    for f in ("sboxes.json", "sboxes_secondary_unverified.json"):
        with open(os.path.join(here, f), encoding="utf-8") as fh:
            for k, v in json.load(fh).items():
                if not k.startswith("_"):
                    used[k] = v.get("table") or [int(x, 16) for x in v.get("table_hex", [])]
    out = {}
    for name, (src, prim) in parse_all().items():
        n = len(used[name])
        ok_perm = sorted(prim) == list(range(n))
        same = prim == used[name]
        out[name] = {"primary_source": src, "parsed_is_permutation": ok_perm, "matches_table_used": same}
        print(f"{name:14s} parsed {len(prim):3d} values, permutation={ok_perm}, matches the table used={same}  [{src}]")
    with open(os.path.join(here, "sboxes_primary_check.json"), "w") as fh:
        json.dump(out, fh, indent=1)
