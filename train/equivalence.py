"""Physical equivalence of decodes across key types."""
from decode import CATALOG


def physically_equivalent(fam_a, codes_a, fam_b, codes_b, tol_root=0.008, tol_pos=0.015):
    """True when two decodes describe the same physical cuts (inches, catalog geometry): same number
    of cuts, positions within tol_pos and root depths within tol_root. Near-identical key types (e.g.
    Lockwood LW4 and Schlage SC1) cannot be told apart from a photo; the cut key is the same."""
    a = next(f for f in CATALOG if f["id"] == fam_a)
    b = next(f for f in CATALOG if f["id"] == fam_b)
    if a["pins"] != b["pins"] or len(codes_a) != len(codes_b) or a["stop"] != b["stop"]:
        return False
    for i, (ca, cb) in enumerate(zip(codes_a, codes_b)):
        if abs((a["first_cut"] + i * a["spacing"]) - (b["first_cut"] + i * b["spacing"])) > tol_pos:
            return False
        ra = a["root0"] - (ca - a["depths"][0]) * a["increment"]
        rb = b["root0"] - (cb - b["depths"][0]) * b["increment"]
        if abs(ra - rb) > tol_root:
            return False
    return True
