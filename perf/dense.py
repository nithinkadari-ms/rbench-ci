"""usage: dense.py FOLDER. PDFs whose every character is placed alone: text500 (500 pages of text), table100 and table101 (numbers in ruled
tables, at and over the page bound of the checks beside the conversion), table25."""
import os, random, sys, zlib
def pdf(path, pages, kind):
    out, at = bytearray(b"%PDF-1.7\n"), []; rnd = random.Random(7)
    def obj(body): at.append(len(out)); out.extend(b"%d 0 obj\n" % len(at) + body + b"\nendobj\n"); return len(at)
    font = obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>"); tree = font + 1 + 2 * pages; kids = []
    for p in range(pages):
        c = ["BT /F1 9 Tf"]; put = lambda x, y, s: c.extend(f"1 0 0 1 {x + 5.4 * k:.1f} {y} Tm ({ch}) Tj" for k, ch in enumerate(s) if ch != " ")
        if kind == "text":
            for r in range(52): put(60, 740 - 13 * r, " ".join("".join(rnd.choice("abcdefghilmnoprstuv") for _ in range(rnd.randint(2, 9))) for _ in range(20))[:88])
            c.append("ET")
        else:
            put(60, 750, f"Table {p + 1}. Values by group and year")
            for r in range(44):
                for k in range(9): put(62 + 54 * k, 722 - 15 * r, ("Year" if k == 0 else f"G{k}") if r == 0 else str(1900 + r) if k == 0 else f"{rnd.randint(1000000, 9999999)}")
            c.append("ET 0.5 w"); c.extend(f"58 {734 - 15 * r} m 546 {734 - 15 * r} l S" for r in range(45)); c.extend(f"{58 + 54.2 * k:.1f} 734 m {58 + 54.2 * k:.1f} 74 l S" for k in range(10))
        data = zlib.compress("\n".join(c).encode()); s = obj(b"<< /Length %d /Filter /FlateDecode >>\nstream\n" % len(data) + data + b"\nendstream")
        kids.append(obj(b"<< /Type /Page /Parent %d 0 R /MediaBox [0 0 612 792] /Contents %d 0 R /Resources << /Font << /F1 %d 0 R >> >> >>" % (tree, s, font)))
    obj(b"<< /Type /Pages /Count %d /Kids [%s] >>" % (pages, b" ".join(b"%d 0 R" % k for k in kids))); root = obj(b"<< /Type /Catalog /Pages %d 0 R >>" % tree)
    start = len(out); out.extend(b"xref\n0 %d\n0000000000 65535 f \n" % (len(at) + 1) + b"".join(b"%010d 00000 n \n" % x for x in at) + b"trailer << /Size %d /Root %d 0 R >>\nstartxref\n%d\n%%%%EOF" % (len(at) + 1, root, start)); open(path, "wb").write(out)
os.makedirs(sys.argv[1] + "/dense", exist_ok=True)
for name, pages, kind in (("text500", 500, "text"), ("table100", 100, "table"), ("table101", 101, "table"), ("table25", 25, "table")): pdf(f"{sys.argv[1]}/dense/{name}.pdf", pages, kind); print(name, os.path.getsize(f"{sys.argv[1]}/dense/{name}.pdf") // 1024, "KB")
