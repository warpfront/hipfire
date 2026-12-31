#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Regenerate the Tekken tokenizer exact-equality fixtures.

Output (default --out): crates/hipfire-runtime/tests/fixtures/tekken_tokenizer/
    tekken.json   small synthetic Tekken file (same schema as the published ones)
    cases.jsonl   one case per line: {"text": ..., "ids": [...]}

Reference = tiktoken `Encoding(pat_str, mergeable_ranks, special_tokens={})
.encode_ordinary(text)`, every id shifted by the number of special tokens, which
is what mistral-common's `Tekkenizer.encode(text, bos=False, eos=False)` does.
The cases hold no special-token literals: the reference never matches them.

With `--tekken FILE` no synthetic file is written; the cases are encoded with that
file instead (used to check a published tekken.json, which is not committed).

The committed files come from `--fuzz 500 README.md CONTRIBUTING.md QUANTIZE.md`,
the three repository documents as they were in the commit that added the fixture,
docs/QUANTIZE.md with CRLF line ends. Later edits to them change the output.

Requirements: python3, tiktoken==0.13.0, regex (generation only).
"""
import argparse
import base64
import collections
import json
import pathlib
import random

import regex
import tiktoken

PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
SPECIALS = ["<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[TOOL_CALLS]", "[THINK]", "[/THINK]"]
NUM_SPECIAL = 40  # 24 listed, 16 left out: a reader has to fill them in
NUM_LISTED = 24
VOCAB_USED = 2304
VOCAB_IN_FILE = 2400  # more entries than default_vocab_size admits

SAMPLES = [
    "The quick brown fox jumps over the lazy dog, twice: 12 times 3456 is 41472.",
    "Az árvíztűrő tükörfúrógép 1234567 fordulatot tett meg 2026. december 25-én.",
    "Größere Straßen führen über die Brücke; ça coûte 1 234,50 € à Orléans.",
    "Быстрая коричневая лиса прыгает через ленивую собаку. ΑΒΓ αβγ Ωμέγα",
    "素早い茶色の狐が怠け者の犬を飛び越える。한국어 문장도 있습니다. 中文句子也有。",
    "العربية نصٌّ مع حركات، हिन्दी में भी एक वाक्य है, ภาษาไทยก็มี",
    "fn main() {\n    let x: u32 = 0xFF_u32;\n\tprintln!(\"{x:?}\");\r\n}\r\n",
    "def f(a, b=None):\n    return [i ** 2 for i in range(10) if i % 3 != 0]\n\n\n",
    "{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Budapest\", \"days\": 3}}",
    "https://example.org/a/b?c=d&e=f#frag  //comment\n/* block */ </div>\n\n<p>",
    "iPhone McDonald HTTPServer camelCase SCREAMING_SNAKE x1y22z333 v1.2.3-rc4",
    "\U0001f600\U0001f468\u200d\U0001f469\u200d\U0001f467 emoji \U0001f1ed\U0001f1fa flag \u2764\ufe0f heart",
]
EDGE = [
    "", " ", "  ", "   ", "\n", "\r\n", "\n\n\n", "\t", " \t ", "a  b", "a   b", "a \n b", "a  \n\n  b  ",
    "x\t\ty", "trailing   ", "   leading", "\u00a0nbsp\u00a0\u00a0x", "\u3000wide\u3000\u3000x", "\u2028sep\u2029",
    "1", "12", "123", "1234", "12345", "123456", "1234567", "1" * 40, "a1b22c333d4444", "1,234,567.89", "3.14159",
    "٣٤٥٦٧", "①②③④⑤", "½¾⅓⅔ⅤⅥ", "1\u0301234", "x²³⁴⁵", "12٣٤5", "e\u0301clair", "\u0301", "\u0301\u0302abc", " \u0301x",
    "ABC", "Abc", "aBC", "ABCdef", "abcDEF", "ABCdefGHI", "ǅungla", "ʰa", "ªº", "ΑΒΓαβγ", "ИИИиии", " Hello", "\tHello", ".Hello", "-HELLO-world",
    "...", " ...", "!!!\n\n", "?!\r\n/", "a/b//c\n/d", "://", "''\"\"", "don't I'LL we're", "\u0000\u0001\u0007\u007f", "\ufeffbom", "\ufffd",
    "aaaa", "aaaaa", "aaaaaaa", "abababab", "qzx", "qzxqzx", " qzx", "zxq", "\U0001f600" * 5, "a" * 300, " " * 100, " " * 100 + "x",
]


def split_words(text):
    return [m.group(0).encode() for m in regex.finditer(PATTERN, text)]


def train(texts, size):
    words = collections.Counter(w for t in texts for w in split_words(t))
    seqs = [([bytes([b]) for b in w], c) for w, c in sorted(words.items())]
    toks = [bytes([b]) for b in range(256)]
    seen = set(toks)
    while len(toks) < size:
        pairs = collections.Counter()
        for s, c in seqs:
            for a, b in zip(s, s[1:]):
                pairs[a, b] += c
        cand = [(-n, a + b, a, b) for (a, b), n in pairs.items()]
        if not cand:
            raise SystemExit("not enough training text")
        _, new, a, b = min(cand)
        if new not in seen:
            seen.add(new)
            toks.append(new)
        for s, _ in seqs:
            i = 0
            while i < len(s) - 1:
                if s[i] + s[i + 1] == new:
                    s[i : i + 2] = [new]
                i += 1
    return toks


def synthetic(texts):
    # Tokens that merging alone cannot build (only the whole-piece lookup finds them),
    # and one token with two possible last merges.
    extra = [b"qzx", b" qzx", b"abab", b"bab", b"ab", b"aa", b"aaa"]
    toks = [t for t in train(texts, VOCAB_USED) if t not in extra]
    toks = toks[: VOCAB_USED - len(extra)] + extra
    cut = [b"cut%03d" % i for i in range(VOCAB_IN_FILE - VOCAB_USED)]
    vocab = [
        {"rank": i, "token_bytes": base64.b64encode(t).decode(), "token_str": t.decode("utf-8", "ignore") or None}
        for i, t in enumerate(toks + cut)
    ]
    special = [
        {"rank": i, "token_str": SPECIALS[i] if i < len(SPECIALS) else f"<SPECIAL_{i}>", "is_control": SPECIALS[i][:6] != "[THINK" if i < len(SPECIALS) else True}
        for i in range(NUM_LISTED)
    ]
    config = {
        "pattern": PATTERN,
        "num_vocab_tokens": VOCAB_IN_FILE,
        "default_vocab_size": NUM_SPECIAL + VOCAB_USED,
        "default_num_special_tokens": NUM_SPECIAL,
        "version": "v15",
    }
    return {"config": config, "vocab": vocab, "special_tokens": special}


def fuzz(rng, count, longest):
    pools = [
        "abcdefghijklmnopqrstuvwxyz", "ABCDEFGHIJ", "0123456789", " ", " \t\n\r", ".,;:!?/\\-_()[]{}<>\"'`", "áéíóöőúüűÁÉÍÓÖŐÚÜŰ",
        "абвгдАБВГД", "αβγΑΒΓ", "日本語中文字かなカナ", "한국어", "\u0301\u0302\u0308", "٠١٢٣", "²³½", "\u00a0\u2003\u3000", "\U0001f600\U0001f601\u200d", "ǅʰª", "aab", "qzx",
    ]
    for _ in range(count):
        out = []
        for _ in range(rng.randint(1, longest)):
            pool = rng.choice(pools)
            out.append("".join(rng.choice(pool) for _ in range(rng.randint(1, 7))))
        yield "".join(out)


def main():
    here = pathlib.Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=pathlib.Path, default=here / "crates/hipfire-runtime/tests/fixtures/tekken_tokenizer")
    ap.add_argument("--tekken", type=pathlib.Path)
    ap.add_argument("--fuzz", type=int, default=400)
    ap.add_argument("--longest", type=int, default=12, help="most runs per fuzz case")
    ap.add_argument("texts", nargs="+", type=pathlib.Path, help="text files: training text and one case per paragraph")
    a = ap.parse_args()
    files = [p.read_bytes().decode("utf-8") for p in a.texts]
    a.out.mkdir(parents=True, exist_ok=True)
    if a.tekken:
        d = json.loads(a.tekken.read_bytes())
    else:
        d = synthetic(files + SAMPLES * 3)
        (a.out / "tekken.json").write_text(json.dumps(d, ensure_ascii=True, separators=(",", ":")) + "\n", newline="\n")
    cfg = d["config"]
    shift = cfg["default_num_special_tokens"]
    used = d["vocab"][: cfg["default_vocab_size"] - shift]
    ranks = {base64.b64decode(v["token_bytes"]): v["rank"] for v in used}
    assert len(ranks) == len(used)
    enc = tiktoken.Encoding("tekken", pat_str=cfg["pattern"], mergeable_ranks=ranks, special_tokens={})
    names = [s["token_str"] for s in d["special_tokens"]]
    cases = EDGE + SAMPLES + ["\n".join(SAMPLES)] + files
    cases += [p for f in files for p in f.split("\n\n")][:: 1 if a.tekken else 7]
    cases += list(fuzz(random.Random(20261225), a.fuzz, a.longest))
    seen, lines = set(), []
    for text in cases:
        if text in seen or any(n in text for n in names):
            continue
        seen.add(text)
        ids = [i + shift for i in enc.encode_ordinary(text)]
        assert enc.decode([i - shift for i in ids]) == text
        lines.append(json.dumps({"text": text, "ids": ids}, ensure_ascii=True, separators=(",", ":")))
    (a.out / "cases.jsonl").write_text("\n".join(lines) + "\n", newline="\n")
    print(len(lines), "cases", sum(l.count(",") for l in lines), "ids (about), tiktoken", tiktoken.__version__)


if __name__ == "__main__":
    main()
