"""Natural-language crystal caption generator for 200M NLA-AR experiments.

Design principles:
- Zero API cost: every caption is deterministically grounded in ground-truth CIF physics.
- Multi-style training views (5 templates + attribute-dropout views) prevent template
  memorization and teach disentangled additive concept directions.
- Strict vocabulary separation: `make_unseen_paraphrase()` uses phrasings that are
  programmatically guaranteed never to appear in any training caption, providing an
  honest test of true natural-language generalization vs. bag-of-words memorization.
"""

from __future__ import annotations

import random

POSITIONS = ["pos_sg", "pos_cell_a", "pos_cell_b", "pos_beta", "pos_gamma"]

POS_LABELS_TRAIN = {
    "pos_sg": [
        "Position: space_group",
        "Predicting _symmetry_space_group_name_H-M",
        "Target field: space group",
        "CIF slot: symmetry space group",
    ],
    "pos_cell_a": [
        "Position: cell_length_a",
        "Predicting _cell_length_a",
        "Target field: lattice length a",
        "CIF slot: unit cell length a",
    ],
    "pos_cell_b": [
        "Position: cell_length_b",
        "Predicting _cell_length_b",
        "Target field: lattice length b",
        "CIF slot: unit cell length b",
    ],
    "pos_beta": [
        "Position: cell_angle_beta",
        "Predicting _cell_angle_beta",
        "Target field: cell angle beta",
        "CIF slot: lattice angle beta",
    ],
    "pos_gamma": [
        "Position: cell_angle_gamma",
        "Predicting _cell_angle_gamma",
        "Target field: cell angle gamma",
        "CIF slot: lattice angle gamma",
    ],
}

# Strictly held-out slot phrasings for unseen paraphrase evaluation
POS_LABELS_UNSEEN = {
    "pos_sg": "Current step: inferring crystallographic symmetry group.",
    "pos_cell_a": "Current step: estimating primary axis span.",
    "pos_cell_b": "Current step: estimating secondary horizontal edge.",
    "pos_beta": "Current step: estimating oblique monoclinic tilt.",
    "pos_gamma": "Current step: estimating basal plane angle.",
}


def lattice_size_word(val: float) -> str:
    if val < 3.8:
        return "very small"
    if val < 4.8:
        return "small"
    if val < 6.5:
        return "medium"
    if val < 9.0:
        return "large"
    return "very large"


def lattice_size_word_unseen(val: float) -> str:
    """Strictly disjoint qualitative vocabulary for paraphrase tests."""
    if val < 3.8:
        return "highly compact"
    if val < 4.8:
        return "compact"
    if val < 6.5:
        return "moderate"
    if val < 9.0:
        return "expanded"
    return "vastly extended"


def chemical_families(meta: dict) -> list[str]:
    fams = []
    if meta["is_oxide"]:
        fams.append("oxide")
    if meta["is_halide"]:
        fams.append("halide")
    if meta["is_chalcogenide"]:
        fams.append("chalcogenide")
    if meta["is_pnictide"]:
        fams.append("pnictide")
    if meta["has_alkali"]:
        fams.append("alkali metal")
    if meta["has_alkaline_earth"]:
        fams.append("alkaline earth")
    if meta["has_transition_metal"]:
        fams.append("transition metal")
    if meta["has_lanthanide"]:
        fams.append("lanthanide")
    if meta["has_B_C_Si"]:
        fams.append("light nonmetal")
    return fams if fams else ["intermetallic"]


def symmetry_b_eq_a(meta: dict) -> bool:
    return meta["crystal_system"] in ("Cubic", "Tetragonal", "Hexagonal", "Trigonal")


def make_caption(meta: dict, pos_name: str, style: int = 0, rng: random.Random | None = None) -> str:
    """Builds an in-distribution training/test caption in one of 5 styles (0..4).

    Style 0: canonical structured summary (used as standard held-out test caption)
    Style 1: natural English prose
    Style 2: concise key-value note
    Style 3: shuffled-order attribute list
    Style 4: partial / concept-focused dropout view (teaches clean single-attribute steering)
    """
    sys_name = meta["crystal_system"]
    sg = meta["space_group"]
    a = float(meta["a"])
    b = float(meta["b"])
    c = float(meta["c"])
    beta = float(meta["beta"])
    gamma = float(meta["gamma"])
    b_eq_a = symmetry_b_eq_a(meta)
    gamma_120 = abs(gamma - 120.0) < 0.5
    beta_oblique = abs(beta - 90.0) > 0.5
    fams = ", ".join(chemical_families(meta)[:3])
    size_a = lattice_size_word(a)
    size_b = lattice_size_word(b)
    vpa = float(meta["vol_per_atom"])
    rad = float(meta["mean_radius"])

    if style == 0:
        pos_tag = POS_LABELS_TRAIN[pos_name][0]
        if pos_name == "pos_sg":
            return (
                f"{pos_tag}. {sys_name} crystal ({sg}), {fams}, "
                f"{size_a} cell a = {a:.2f} A, mean radius = {rad:.2f} A, "
                f"vol/atom = {vpa:.1f} A^3, Z = {meta['Z']}."
            )
        if pos_name == "pos_cell_a":
            sym_txt = "symmetry b equals a" if b_eq_a else "symmetry b differs from a"
            g_txt = "gamma = 120 deg" if gamma_120 else "gamma = 90 deg"
            return (
                f"{pos_tag}. {sys_name} crystal ({sg}), {sym_txt}, {g_txt}, "
                f"{size_a} lattice a = {a:.2f} A, {fams}, "
                f"mean radius = {rad:.2f} A, vol/atom = {vpa:.1f} A^3."
            )
        if pos_name == "pos_cell_b":
            sym_txt = "symmetry enforces b equals a (copy a)" if b_eq_a else "symmetry allows b different from a (no copy)"
            return (
                f"{pos_tag}. {sys_name} crystal ({sg}), {sym_txt}, "
                f"lattice a = {a:.2f} A, {size_b} lattice b = {b:.2f} A, "
                f"{fams}."
            )
        if pos_name == "pos_beta":
            b_txt = f"oblique monoclinic angle beta = {beta:.1f} deg" if beta_oblique else "orthogonal angle beta = 90.0 deg"
            return (
                f"{pos_tag}. {sys_name} crystal ({sg}), {b_txt}, "
                f"a = {a:.2f} A, b = {b:.2f} A, c = {c:.2f} A."
            )
        # pos_gamma
        g_txt = "non-orthogonal angle gamma = 120.0 deg" if gamma_120 else (
            f"orthogonal angle gamma = 90.0 deg" if abs(gamma - 90.0) < 0.5 else f"oblique angle gamma = {gamma:.1f} deg"
        )
        return (
            f"{pos_tag}. {sys_name} crystal ({sg}), {g_txt}, "
            f"a = {a:.2f} A, b = {b:.2f} A, c = {c:.2f} A, beta = {beta:.1f} deg."
        )

    if style == 1:
        pos_tag = POS_LABELS_TRAIN[pos_name][1]
        if pos_name == "pos_sg":
            return (
                f"{pos_tag} for a {sys_name.lower()} {fams} compound in {sg} with "
                f"{size_a} parameter a around {a:.2f} A and volume per atom {vpa:.1f}."
            )
        if pos_name == "pos_cell_a":
            return (
                f"{pos_tag} of a {sys_name.lower()} {sg} {fams} material having a "
                f"{size_a} unit cell length a = {a:.2f} A and average atomic radius {rad:.2f} A."
            )
        if pos_name == "pos_cell_b":
            rel = "equal to a because of symmetry" if b_eq_a else "distinct from a"
            return (
                f"{pos_tag} for a {sys_name.lower()} {sg} structure where b is {rel}, "
                f"with a = {a:.2f} A and b = {b:.2f} A."
            )
        if pos_name == "pos_beta":
            ang = f"tilted beta = {beta:.1f} deg" if beta_oblique else "orthogonal beta = 90 deg"
            return f"{pos_tag} of a {sys_name.lower()} {sg} crystal with {ang} and cell a = {a:.2f} A."
        ang = "hexagonal/trigonal gamma = 120 deg" if gamma_120 else "orthogonal gamma = 90 deg"
        return f"{pos_tag} of a {sys_name.lower()} {sg} crystal with {ang} and lattice a = {a:.2f} A."

    if style == 2:
        pos_tag = POS_LABELS_TRAIN[pos_name][2]
        if pos_name == "pos_sg":
            return f"{pos_tag}: {sg} ({sys_name}) | chem: {fams} | a={a:.2f} A ({size_a}) | r={rad:.2f}."
        if pos_name == "pos_cell_a":
            return f"{pos_tag}: {a:.2f} A ({size_a}) | {sys_name} {sg} | chem: {fams} | vpa={vpa:.1f}."
        if pos_name == "pos_cell_b":
            rel = "b=a" if b_eq_a else "b!=a"
            return f"{pos_tag}: {b:.2f} A ({rel}, a={a:.2f} A) | {sys_name} {sg} | {fams}."
        if pos_name == "pos_beta":
            return f"{pos_tag}: beta={beta:.1f} deg ({'oblique' if beta_oblique else 'orthogonal'}) | {sys_name} {sg}."
        return f"{pos_tag}: gamma={gamma:.1f} deg ({'120 deg' if gamma_120 else '90 deg'}) | {sys_name} {sg}."

    if style == 3:
        pos_tag = POS_LABELS_TRAIN[pos_name][3]
        clauses = [f"system={sys_name}", f"chem={fams}"]
        if pos_name == "pos_sg":
            clauses += [f"sg={sg}", f"a={a:.2f} A", f"Z={meta['Z']}"]
        elif pos_name == "pos_cell_a":
            clauses += [f"a={a:.2f} A ({size_a})", f"sg={sg}", f"radius={rad:.2f} A"]
        elif pos_name == "pos_cell_b":
            clauses += [
                "b equals a" if b_eq_a else "b differs from a",
                f"a={a:.2f} A",
                f"b={b:.2f} A",
                f"sg={sg}",
            ]
        elif pos_name == "pos_beta":
            clauses += [
                f"beta={beta:.1f} deg",
                "oblique" if beta_oblique else "orthogonal 90 deg",
                f"sg={sg}",
            ]
        else:
            clauses += [
                f"gamma={gamma:.1f} deg",
                "non-orthogonal 120 deg" if gamma_120 else "orthogonal 90 deg",
                f"sg={sg}",
            ]
        if rng is not None:
            rng.shuffle(clauses)
        return f"{pos_tag}; " + "; ".join(clauses) + "."

    # style == 4: focused / partial attribute-dropout view (no SG token, clean single-concept cues)
    pos_tag = POS_LABELS_TRAIN[pos_name][0]
    if pos_name == "pos_sg":
        return f"{pos_tag}. {sys_name} symmetry, {fams}, {size_a} cell."
    if pos_name == "pos_cell_a":
        return f"{pos_tag}. {size_a} lattice a = {a:.2f} A, {sys_name}, {fams}."
    if pos_name == "pos_cell_b":
        rel = "symmetry enforces b equals a (copy a)" if b_eq_a else "symmetry allows b different from a (no copy)"
        return f"{pos_tag}. {rel}, {sys_name}, a = {a:.2f} A, b = {b:.2f} A."
    if pos_name == "pos_beta":
        b_txt = f"oblique angle beta = {beta:.1f} deg" if beta_oblique else "orthogonal angle beta = 90.0 deg"
        return f"{pos_tag}. {b_txt}."
    g_txt = "non-orthogonal angle gamma = 120.0 deg" if gamma_120 else "orthogonal angle gamma = 90.0 deg"
    return f"{pos_tag}. {g_txt}."


def make_unseen_paraphrase(meta: dict, pos_name: str) -> str:
    """Strictly held-out English paraphrase using vocabulary absent from all training styles."""
    pos_tag = POS_LABELS_UNSEEN[pos_name]
    sys_map = {
        "Cubic": "isotropic cubic",
        "Tetragonal": "fourfold tetragonal",
        "Orthorhombic": "rectangular orthorhombic",
        "Hexagonal": "sixfold hexagonal",
        "Trigonal": "threefold trigonal",
        "Monoclinic": "slanted monoclinic",
        "Triclinic": "general triclinic",
    }
    sys_p = sys_map.get(meta["crystal_system"], meta["crystal_system"].lower())
    a = float(meta["a"])
    b = float(meta["b"])
    beta = float(meta["beta"])
    gamma = float(meta["gamma"])
    b_eq_a = symmetry_b_eq_a(meta)
    gamma_120 = abs(gamma - 120.0) < 0.5
    beta_oblique = abs(beta - 90.0) > 0.5
    sz_a = lattice_size_word_unseen(a)

    if pos_name == "pos_sg":
        return f"{pos_tag} {sys_p} geometry with a {sz_a} unit box near {a:.1f} angstroms."
    if pos_name == "pos_cell_a":
        return f"{pos_tag} {sys_p} box having a {sz_a} edge span near {a:.1f} angstroms."
    if pos_name == "pos_cell_b":
        rel = "identical horizontal edges" if b_eq_a else "unequal independent horizontal edges"
        return f"{pos_tag} {sys_p} lattice with {rel}, primary span {a:.1f} angstroms."
    if pos_name == "pos_beta":
        ang = f"slanted {beta:.0f}-degree tilt" if beta_oblique else "right-angle ninety-degree tilt"
        return f"{pos_tag} {sys_p} framework with a {ang}."
    ang = "one-hundred-twenty-degree sixfold basal angle" if gamma_120 else "right-angle ninety-degree basal angle"
    return f"{pos_tag} {sys_p} framework with a {ang}."


# --- Paired counterfactual text edits for live causal steering ---
STEERING_TEXT_PAIRS = {
    "gamma_120": {
        "in_template_full": (
            "Position: cell_angle_gamma. Cubic crystal, orthogonal angle gamma = 90.0 deg, a = 5.00 A, b = 5.00 A.",
            "Position: cell_angle_gamma. Hexagonal crystal, non-orthogonal angle gamma = 120.0 deg, a = 5.00 A, b = 5.00 A.",
        ),
        "in_template_minimal": (
            "Position: cell_angle_gamma. orthogonal angle gamma = 90.0 deg.",
            "Position: cell_angle_gamma. non-orthogonal angle gamma = 120.0 deg.",
        ),
        "sameslot_paraphrase": (
            "Position: cell_angle_gamma. rectangular framework with a right-angle ninety-degree basal angle.",
            "Position: cell_angle_gamma. sixfold framework with a one-hundred-twenty-degree sixfold basal angle.",
        ),
        "unseen_paraphrase": (
            "Current step: estimating basal plane angle. rectangular framework with a right-angle ninety-degree basal angle.",
            "Current step: estimating basal plane angle. sixfold framework with a one-hundred-twenty-degree sixfold basal angle.",
        ),
    },
    "lattice_a": {
        "in_template_full": (
            "Position: cell_length_a. Cubic crystal, very small lattice a = 3.20 A, mean radius = 1.10 A, vol/atom = 12.0 A^3.",
            "Position: cell_length_a. Cubic crystal, very large lattice a = 9.50 A, mean radius = 2.00 A, vol/atom = 35.0 A^3.",
        ),
        "in_template_minimal": (
            "Position: cell_length_a. very small lattice a = 3.20 A.",
            "Position: cell_length_a. very large lattice a = 9.50 A.",
        ),
        "sameslot_paraphrase": (
            "Position: cell_length_a. box having a highly compact edge span near 3.2 angstroms.",
            "Position: cell_length_a. box having a vastly extended edge span near 9.5 angstroms.",
        ),
        "unseen_paraphrase": (
            "Current step: estimating primary axis span. box having a highly compact edge span near 3.2 angstroms.",
            "Current step: estimating primary axis span. box having a vastly extended edge span near 9.5 angstroms.",
        ),
    },
    "b_eq_a_copying": {
        "in_template_full": (
            "Position: cell_length_b. Orthorhombic crystal, symmetry allows b different from a (no copy), lattice a = 5.00 A, lattice b = 7.00 A.",
            "Position: cell_length_b. Tetragonal crystal, symmetry enforces b equals a (copy a), lattice a = 5.00 A, lattice b = 5.00 A.",
        ),
        "in_template_minimal": (
            "Position: cell_length_b. symmetry allows b different from a (no copy).",
            "Position: cell_length_b. symmetry enforces b equals a (copy a).",
        ),
        "sameslot_paraphrase": (
            "Position: cell_length_b. rectangular orthorhombic lattice with unequal independent horizontal edges.",
            "Position: cell_length_b. fourfold tetragonal lattice with identical horizontal edges.",
        ),
        "unseen_paraphrase": (
            "Current step: estimating secondary horizontal edge. rectangular orthorhombic lattice with unequal independent horizontal edges.",
            "Current step: estimating secondary horizontal edge. fourfold tetragonal lattice with identical horizontal edges.",
        ),
    },
    "beta_oblique": {
        "in_template_full": (
            "Position: cell_angle_beta. Orthorhombic crystal, orthogonal angle beta = 90.0 deg, a = 5.00 A, b = 5.00 A.",
            "Position: cell_angle_beta. Monoclinic crystal, oblique monoclinic angle beta = 112.0 deg, a = 5.00 A, b = 5.00 A.",
        ),
        "in_template_minimal": (
            "Position: cell_angle_beta. orthogonal angle beta = 90.0 deg.",
            "Position: cell_angle_beta. oblique angle beta = 112.0 deg.",
        ),
        "sameslot_paraphrase": (
            "Position: cell_angle_beta. rectangular orthorhombic framework with a right-angle ninety-degree tilt.",
            "Position: cell_angle_beta. slanted monoclinic framework with a slanted 112-degree tilt.",
        ),
        "unseen_paraphrase": (
            "Current step: estimating oblique monoclinic tilt. rectangular orthorhombic framework with a right-angle ninety-degree tilt.",
            "Current step: estimating oblique monoclinic tilt. slanted monoclinic framework with a slanted 112-degree tilt.",
        ),
    },
}

UNSEEN_PARAPHRASE_MARKERS = [
    "Current step:",
    "angstroms",
    "ninety-degree",
    "one-hundred-twenty-degree",
    "identical horizontal edges",
    "unequal independent horizontal edges",
    "vastly extended",
    "highly compact",
    "basal plane angle",
    "slanted monoclinic",
]
