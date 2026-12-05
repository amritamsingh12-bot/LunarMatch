import math, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from lunarmatch.config import Config
from lunarmatch.types import PairFeatures
from lunarmatch.difficulty import subscores, difficulty
from lunarmatch.router import route_rules
from lunarmatch.metadata import parse_pds4_label, MissingMetadata
from lunarmatch.predictor import LearnedRouter
from lunarmatch.synth import make_pair, grid_error
from lunarmatch import LunarMatch

cfg = Config()


def feat(**kw):
    base = dict(d_elev=0, d_azim=0, e_min=40, slope_mean=5, roughness=5, entropy=6.5,
                crater_density=1.0, n_craters=20, scale_ratio=1.0, sensors=frozenset(["SYNTH"]))
    base.update(kw)
    return PairFeatures(**base)


def test_eq1_sun_term():
    d = subscores(feat(d_elev=30, d_azim=90, e_min=40), cfg)
    assert abs(d["sun"] - 1.0) < 1e-9                       # 1/2(1+1)
    d = subscores(feat(e_min=0), cfg)
    assert d["sun"] == 1.0                                  # (15-0)/15
    d = subscores(feat(d_elev=15, d_azim=0, e_min=30), cfg)
    assert abs(d["sun"] - 0.25) < 1e-9


def test_eq3_scale_and_eq4():
    d = subscores(feat(scale_ratio=270), cfg)
    assert abs(d["scale"] - math.log(270) / math.log(300)) < 1e-9
    D, R = difficulty(d, cfg)
    assert abs(D + R - 1) < 1e-12 and abs(sum(cfg.w.values()) - 1) < 1e-12


def _route(f):
    d = subscores(f, cfg); D, R = difficulty(d, cfg)
    return route_rules(f, d, D, R, cfg)[0]


def test_router_cases():
    assert _route(feat()) == "classical"
    assert _route(feat(e_min=3, d_elev=5, d_azim=40)) == "structural"            # heavy shadow + craters
    assert _route(feat(e_min=3, crater_density=0.01, n_craters=1)) in ("invariant", "learned", "abstain")
    assert _route(feat(d_elev=25, d_azim=80, e_min=20, entropy=3, roughness=0,
                       sensors=frozenset(["DFSAR", "SELENE"]), scale_ratio=40, crater_density=0.0, n_craters=0)) == "abstain"


def test_router_unavailable_falls_back():
    f = feat(d_elev=20, d_azim=60, e_min=25, scale_ratio=60, entropy=5)
    d = subscores(f, cfg); D, R = difficulty(d, cfg)
    name, _ = route_rules(f, d, D, R, cfg, available={"classical", "invariant", "structural"})
    assert name != "learned"


def test_metadata_missing_is_explicit(tmp_path):
    p = tmp_path / "x.xml"; p.write_text("<a><b>1</b></a>")
    try:
        parse_pds4_label(str(p)); assert False
    except MissingMetadata as e:
        assert "sun_el" in str(e)


def test_learned_router_tiebreak_and_abstain():
    assert LearnedRouter.choose({"classical": .8, "invariant": .82, "structural": .1}, .5, .05)[0] == "classical"
    assert LearnedRouter.choose({"classical": .2, "invariant": .3, "structural": .1}, .5, .05)[0] == "abstain"


def test_end_to_end_easy_pair_recovers_ground_truth():
    p = make_pair(np.random.default_rng(1), sun_a=(40, 90), sun_b=(45, 100), crater_density=0.6)
    r = LunarMatch().run(p["img_a"], p["img_b"], p["meta_a"], p["meta_b"], p["dem_a"])
    assert r.status == "ACCEPT" and r.strategy == "classical"
    assert grid_error(r.H, p["H_gt"], p["img_a"].shape) < 1.0


def test_abstains_on_noise_pair():
    rng = np.random.default_rng(0)
    p = make_pair(rng, sun_a=(40, 90), sun_b=(45, 100))
    p["img_b"] = rng.integers(0, 255, p["img_b"].shape, dtype=np.uint8)           # unrelated image
    r = LunarMatch().run(p["img_a"], p["img_b"], p["meta_a"], p["meta_b"], p["dem_a"])
    assert r.status == "ABSTAIN"
