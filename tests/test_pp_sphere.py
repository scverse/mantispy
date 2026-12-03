"""Sphering on reference sets that are too small to define a covariance."""

import logging
import re

import numpy as np
import pytest

import mantispy as mt
from mantispy.pp._sphere import _extend_epsilon


def _recipe_grid():
    """The fixed jump-profiling-recipe grid the auto search starts from."""
    return 10.0 ** np.random.default_rng((6, 12, 2022)).uniform(-5.0, 3.0, 25)


def test_a_plate_with_one_control_well_raises_rather_than_zeroing_it(wells):
    """With a single reference row the rank guard `rank == n_obs - 1` reads `0 == 0`, the padded singular values are all zero, and the plate's X would come back all zero."""
    control = np.zeros(wells.n_obs, dtype=bool)
    plate = wells.obs["Metadata_Plate"].to_numpy()
    control[np.flatnonzero(plate == plate[0])[:4]] = True
    control[np.flatnonzero(plate != plate[0])[0]] = True  # a single control well on the other plate
    wells.obs["Metadata_Control"] = control
    wells.obs["Metadata_Control_Type"] = np.where(control, "negcon", "treatment")

    with pytest.raises(ValueError, match="at least 2 reference rows"):
        mt.pp.sphere(wells, method="ZCA", by="Metadata_Plate")


def _batched(n_batches=3, per_batch=40, n_features=6, effect=3.0, seed=0):
    """Batches whose controls share a mean but not a covariance, which is what CORAL aligns.

    A shift alone would be removed by the centring that precedes CORAL, so each batch mixes its features differently and the perturbation pushes along one fixed direction.
    """
    import anndata as ad
    import pandas as pd

    from mantispy._core.schema import stamp

    generator = np.random.default_rng(seed)
    direction = generator.normal(size=n_features)
    blocks, frames = [], []
    for batch in range(n_batches):
        mixing = generator.normal(size=(n_features, n_features))
        values = generator.normal(size=(per_batch, n_features)) @ mixing
        treated = np.arange(per_batch) % 4 == 0
        values[treated] += effect * direction
        blocks.append(values)
        frames.append(
            pd.DataFrame(
                {
                    "Metadata_Batch": f"B{batch}",
                    "Metadata_Plate": f"P{batch}",
                    "Metadata_Well": [f"A{index + 1:02d}" for index in range(per_batch)],
                    "Metadata_Perturbation": np.where(treated, "compound", "DMSO"),
                    "Metadata_Control": ~treated,
                    "Metadata_Control_Type": np.where(treated, "treatment", "negcon"),
                }
            )
        )

    obs = pd.concat(frames, ignore_index=True)
    obs.index = [str(index) for index in range(len(obs))]
    adata = ad.AnnData(X=np.vstack(blocks).astype(np.float32), obs=obs)
    adata.var_names = [f"Cells_AreaShape_F{index}" for index in range(n_features)]
    stamp(adata, resolution="well")
    return adata


def _plantable(seed=0, n_groups=8, per_group=6, n_control=48):
    """A screen where replicate structure lives in a few directions buried under nuisance and noise.

    The signal separating the perturbation groups is a small, moderate-variance subspace.
    It is drowned in the raw profiles by several high-variance nuisance directions that no group owns, and whitening with a tiny epsilon brings a stack of near-degenerate pure-noise directions up to unit weight, so both the fixed default and the grid edges score worse than an interior candidate that suppresses the degenerate noise while equalising the nuisance.
    """
    import anndata as ad
    import pandas as pd

    from mantispy._core.schema import stamp

    rng = np.random.default_rng(seed)
    n_signal, n_nuisance, n_degenerate = 2, 3, 8
    n_features = n_signal + n_nuisance + n_degenerate
    n = n_control + n_groups * per_group

    values = np.zeros((n, n_features))
    # Signal: controls sit at the origin with unit spread; each group sits at its own well-separated centre.
    centres = rng.normal(size=(n_groups, n_signal)) * 3.0
    values[:n_control, :n_signal] = rng.normal(size=(n_control, n_signal))
    labels = ["DMSO"] * n_control
    row = n_control
    for group in range(n_groups):
        values[row : row + per_group, :n_signal] = centres[group] + rng.normal(scale=0.3, size=(per_group, n_signal))
        labels += [f"p{group:02d}"] * per_group
        row += per_group
    # Nuisance: high variance shared by every well, so it dominates the raw cosine geometry.
    values[:, n_signal : n_signal + n_nuisance] = rng.normal(scale=15.0, size=(n, n_nuisance))
    # Degenerate: tiny variance pure noise; harmless until whitening with a tiny epsilon normalises it up.
    values[:, n_signal + n_nuisance :] = rng.normal(scale=0.1, size=(n, n_degenerate))

    obs = pd.DataFrame(
        {
            "Metadata_Plate": "P1",
            "Metadata_Well": [f"A{index + 1:04d}" for index in range(n)],
            "Metadata_Perturbation": labels,
            "Metadata_Control": [label == "DMSO" for label in labels],
            "Metadata_Control_Type": ["negcon" if label == "DMSO" else "treatment" for label in labels],
        },
        index=[str(index) for index in range(n)],
    )
    adata = ad.AnnData(X=values.astype(np.float32), obs=obs)
    adata.var_names = [f"Cells_AreaShape_F{index}" for index in range(n_features)]
    stamp(adata, resolution="well")
    return adata


def _combined_map(adata):
    """The combined activity/replicability mAP a float epsilon produces, scored the public way."""
    import mantispy as mt

    activity = mt.tl.map(adata, mode="activity", null_size=100, seed=0, copy=True)
    replicability = mt.tl.map(adata, mode="replicability", null_size=100, seed=0, copy=True)
    return (activity.uns["mantispy"]["map"]["score"].mean() + replicability.uns["mantispy"]["map"]["score"].mean()) / 2


def test_auto_starts_from_the_recipe_grid_and_is_seed_deterministic():
    """The search still scores the recipe's fixed grid, reproduced from the same seed, and is deterministic."""
    adata = _plantable()
    mt.pp.sphere(adata, method="ZCA", epsilon="auto")

    grid = np.asarray(adata.uns["mantispy"]["sphere_epsilon"]["grid"])
    recipe = _recipe_grid()
    # Every recipe candidate is still scored; opportunistic sampling only adds more around and beyond it.
    assert grid.shape[0] >= recipe.shape[0]
    assert np.isin(recipe, grid).all()

    again = _plantable()
    mt.pp.sphere(again, method="ZCA", epsilon="auto")
    np.testing.assert_array_equal(grid, np.asarray(again.uns["mantispy"]["sphere_epsilon"]["grid"]))
    assert adata.uns["mantispy"]["sphere_epsilon"]["epsilon"] == again.uns["mantispy"]["sphere_epsilon"]["epsilon"]


def test_auto_probes_both_epsilon_regimes():
    """Opportunistic sampling always steps past both the low and the high end of the recipe grid."""
    adata = _plantable()
    mt.pp.sphere(adata, method="ZCA", epsilon="auto")

    grid = np.asarray(adata.uns["mantispy"]["sphere_epsilon"]["grid"])
    recipe = _recipe_grid()
    assert grid.min() < recipe.min()
    assert grid.max() > recipe.max()


def test_auto_records_chosen_value_grid_and_scores():
    """uns holds the chosen float alongside every candidate and its score, sorted by epsilon."""
    adata = _plantable()
    mt.pp.sphere(adata, method="ZCA", epsilon="auto")

    info = adata.uns["mantispy"]["sphere_epsilon"]
    grid = np.asarray(info["grid"])
    scores = np.asarray(info["scores"])
    assert grid.shape == scores.shape
    assert grid.shape[0] >= 25
    assert np.all(np.diff(grid) > 0)
    assert isinstance(info["epsilon"], float)
    assert info["epsilon"] == pytest.approx(grid[int(np.argmax(scores))])
    assert np.isfinite(adata.X).all()


def test_auto_beats_the_fixed_default_and_picks_an_interior_candidate():
    """The planted screen has an interior optimum, so the sweep beats both grid edges and the below-grid default."""
    adata = _plantable()
    auto = mt.pp.sphere(adata, method="ZCA", epsilon="auto", copy=True)

    info = auto.uns["mantispy"]["sphere_epsilon"]
    scores = np.asarray(info["scores"])
    grid = np.asarray(info["grid"])
    best = int(np.argmax(scores))

    # The grid is sorted by epsilon, so "edge" means the extreme epsilon value: the optimum is interior to it.
    assert grid.min() < grid[best] < grid.max()
    assert scores[best] > scores[int(np.argmin(grid))]
    assert scores[best] > scores[int(np.argmax(grid))]

    fixed = mt.pp.sphere(adata, method="ZCA", epsilon=1e-6, copy=True)
    assert scores[best] > _combined_map(fixed)


def test_extend_epsilon_walks_into_the_high_regime():
    """An optimum above the recipe grid is reached by expanding the high end."""

    def objective(epsilon):  # a single peak well above the grid's top
        return -((np.log10(epsilon) - 6.0) ** 2)

    scored = {float(candidate): objective(float(candidate)) for candidate in _recipe_grid()}
    _extend_epsilon(scored, objective)

    assert max(scored) > _recipe_grid().max()  # it sampled beyond the high end
    assert max(scored, key=scored.get) > 1e3  # and chose a high-regime value


def test_extend_epsilon_walks_into_the_low_regime():
    """An optimum below the recipe grid is reached by expanding the low end."""

    def objective(epsilon):  # a single peak well below the grid's bottom
        return -((np.log10(epsilon) + 7.0) ** 2)

    scored = {float(candidate): objective(float(candidate)) for candidate in _recipe_grid()}
    _extend_epsilon(scored, objective)

    assert min(scored) < _recipe_grid().min()  # it sampled past the low end
    assert max(scored, key=scored.get) < 1e-5  # and chose a low-regime value


def test_extend_epsilon_refines_an_interior_optimum():
    """An optimum between two coarse grid points is approached by bisection, not expansion."""

    def objective(epsilon):  # a single peak at epsilon == 1, between recipe candidates
        return -(np.log10(epsilon) ** 2)

    scored = {float(candidate): objective(float(candidate)) for candidate in _recipe_grid()}
    before = max(scored, key=scored.get)
    _extend_epsilon(scored, objective)
    after = max(scored, key=scored.get)

    assert len(scored) > 25  # more candidates were sampled
    assert abs(np.log10(after)) < abs(np.log10(before))  # the refinement landed closer to the true optimum


def test_auto_without_the_columns_or_reference_it_needs_names_the_gap():
    """Asking for auto without the replicate grouping or a negcon reference raises, naming each gap."""
    adata = _plantable()

    missing_label = adata.copy()
    del missing_label.obs["Metadata_Perturbation"]
    with pytest.raises(ValueError, match="Metadata_Perturbation"):
        mt.pp.sphere(missing_label, method="ZCA", epsilon="auto")

    missing_reference = adata.copy()
    del missing_reference.obs["Metadata_Control_Type"]
    with pytest.raises(ValueError, match="Metadata_Control_Type"):
        mt.pp.sphere(missing_reference, method="ZCA", epsilon="auto")


def test_auto_without_replicate_pairs_raises():
    """A screen where every perturbation is a singleton cannot be scored, so the guard fires."""
    adata = _plantable()
    treated = ~adata.obs["Metadata_Control"].to_numpy(dtype=bool)
    labels = adata.obs["Metadata_Perturbation"].to_numpy().copy()
    labels[treated] = [f"singleton{index}" for index in range(int(treated.sum()))]
    adata.obs["Metadata_Perturbation"] = labels

    with pytest.raises(ValueError, match="needs replicate pairs to score"):
        mt.pp.sphere(adata, method="ZCA", epsilon="auto")


def test_auto_with_no_treated_wells_raises():
    """An all-controls object leaves nothing to score, and an empty count must not read nan < 2 as False."""
    adata = _plantable()
    adata.obs["Metadata_Control"] = np.ones(adata.n_obs, dtype=bool)
    adata.obs["Metadata_Control_Type"] = "negcon"

    with pytest.raises(ValueError, match="needs replicate pairs to score"):
        mt.pp.sphere(adata, method="ZCA", epsilon="auto")


def test_auto_leaves_out_a_profile_at_the_reference_centre(caplog):
    """Such a profile, as KNN imputation makes of an empty well, whitens to zero for every candidate and mAP cannot rank it."""
    adata = _plantable()
    values = adata.X.astype(np.float64)
    control = adata.obs["Metadata_Control"].to_numpy(dtype=bool)
    target = np.flatnonzero(~control)[0]
    values[target] = values[control].mean(axis=0)
    adata.X = values
    without = adata[np.arange(adata.n_obs) != target].copy()

    with caplog.at_level(logging.WARNING, logger="scverse.mantispy"):
        mt.pp.sphere(adata, method="ZCA", epsilon="auto")
    mt.pp.sphere(without, method="ZCA", epsilon="auto")

    assert "equal the reference centre" in caplog.text
    chosen = adata.uns["mantispy"]["sphere_epsilon"]
    assert chosen["epsilon"] == without.uns["mantispy"]["sphere_epsilon"]["epsilon"]
    np.testing.assert_allclose(chosen["scores"], without.uns["mantispy"]["sphere_epsilon"]["scores"], rtol=1e-12)


def test_a_string_epsilon_other_than_auto_is_rejected():
    adata = _plantable()
    with pytest.raises(ValueError, match="epsilon must be a float or 'auto'"):
        mt.pp.sphere(adata, method="ZCA", epsilon="small")


def test_sphere_rejects_an_unknown_svd_solver_and_a_positional_copy():
    """A misspelled solver used to run the full SVD silently, and a positional True after batch used to overwrite X."""
    adata = _plantable()
    with pytest.raises(ValueError, match="svd_solver must be"):
        mt.pp.sphere(adata, method="ZCA", svd_solver="covariance-eigh")
    with pytest.raises(TypeError, match="positional"):
        mt.pp.sphere(adata, "ZCA", "negcon", 1e-2, None, None, "Metadata_Perturbation", "Metadata_Plate", True)


def test_a_float_epsilon_is_unchanged_and_records_no_sweep():
    """The float path still whitens deterministically and leaves no sweep behind it."""
    reference = mt.pp.sphere(_plantable(), method="ZCA", epsilon=1e-2, copy=True)
    again = mt.pp.sphere(_plantable(), method="ZCA", epsilon=1e-2, copy=True)
    np.testing.assert_allclose(np.asarray(reference.X), np.asarray(again.X))
    assert np.isfinite(reference.X).all()
    assert "sphere_epsilon" not in reference.uns.get("mantispy", {})


def test_tvn_keeps_one_component_per_control_when_the_controls_are_few(caplog):
    """The rotation is fitted on the controls, so a control-poor screen comes back narrower than it went in.

    That is why this writes obsm: var would no longer describe the columns.
    Nine controls per batch against eighteen components is also the case the warning is for: the directions a batch's controls do not span have spread that is tiny rather than zero, so the check inside _centre_scale never fires and they are divided by it anyway.
    """
    adata = _batched(n_batches=2, per_batch=12, n_features=20)
    with caplog.at_level(logging.WARNING, logger="scverse.mantispy"):
        mt.pp.tvn(adata, use_rep=None)
    assert "no more reference rows than the 18 components" in caplog.text
    assert adata.obsm["X_tvn"].shape == (adata.n_obs, int(adata.obs["Metadata_Control"].sum()))
    assert np.isfinite(adata.obsm["X_tvn"]).all()


def test_tvn_reads_the_default_representation_and_can_leave_the_original_alone():
    """Every other test passes use_rep=None, which is not the documented default: obsm['X_pca'] is, and a copy has to come back stamped with the result rather than writing through."""
    import scanpy as sc

    adata = _batched()
    sc.pp.pca(adata, n_comps=5)

    aligned = mt.pp.tvn(adata, key_added="X_aligned", copy=True)
    assert aligned.obsm["X_aligned"].shape == (adata.n_obs, 5)
    assert "X_aligned" not in adata.obsm

    with pytest.raises(KeyError, match="Metadata_Nothing"):
        mt.pp.tvn(adata, batch_key="Metadata_Nothing")


def test_tvn_refuses_a_batch_it_cannot_estimate_a_covariance_for():
    adata = _batched(n_batches=2, per_batch=8)
    control = adata.obs["Metadata_Control"].to_numpy(dtype=bool).copy()
    control[np.flatnonzero(adata.obs["Metadata_Batch"].to_numpy() == "B1")[1:]] = False
    adata.obs["Metadata_Control"] = control
    adata.obs["Metadata_Control_Type"] = np.where(control, "negcon", "treatment")

    with pytest.raises(ValueError, match="at least 2"):
        mt.pp.tvn(adata, use_rep=None)
    adata.obs["Metadata_Nothing"] = np.zeros(adata.n_obs, dtype=bool)
    with pytest.raises(ValueError, match="no reference rows"):
        mt.pp.tvn(adata, use_rep=None, reference="Metadata_Nothing")


def test_tvn_says_when_a_batch_cannot_scale_a_dimension(caplog):
    """A batch whose controls are constant in one dimension scales it by 1 and says so.

    The per-batch pass is where this bites: it is fitted on that batch's controls alone.
    """
    adata = _batched(n_batches=2, per_batch=20)
    values = np.asarray(adata.X).copy()
    control = adata.obs["Metadata_Control"].to_numpy(dtype=bool)
    batch = adata.obs["Metadata_Batch"].to_numpy() == "B1"
    # Whole wells are made identical because one constant feature would not survive the PCA as a constant component.
    values[batch & control] = values[np.flatnonzero(batch & control)[0]]
    adata.X = values

    with caplog.at_level(logging.INFO, logger="scverse.mantispy"):
        mt.pp.tvn(adata, use_rep=None)
    assert re.search(r"no spread among the .* of batch 'B1'", caplog.text)
    assert np.isfinite(adata.obsm["X_tvn"]).all()
    # The rotation leaves those components a spread of about 1e-16, not zero, and dividing by it gives finite 1e16s.
    assert np.abs(adata.obsm["X_tvn"]).max() < 1e3


def test_auto_epsilon_honours_label_and_batch():
    adata = _plantable()
    adata.obs["Metadata_Gene"] = adata.obs.pop("Metadata_Perturbation")
    adata.obs["Metadata_Batch"] = adata.obs.pop("Metadata_Plate")
    with pytest.raises(ValueError, match="Metadata_Perturbation"):
        mt.pp.sphere(adata, method="ZCA", epsilon="auto", copy=True)
    out = mt.pp.sphere(adata, method="ZCA", epsilon="auto", label="Metadata_Gene", batch="Metadata_Batch", copy=True)
    assert "sphere_epsilon" in out.uns["mantispy"]


def _tall_reference(n=1000, n_features=20, seed=0):
    """Many more control rows than features, so the auto solver eigendecomposes their covariance."""
    import anndata as ad
    import pandas as pd

    rng = np.random.default_rng(seed)
    values = rng.standard_normal((n, n_features)) @ rng.standard_normal((n_features, n_features))
    obs = pd.DataFrame(
        {
            "Metadata_Plate": np.where(np.arange(n) < n // 2, "p0", "p1"),
            "Metadata_Control_Type": "negcon",
        },
        index=[str(index) for index in range(n)],
    )
    return ad.AnnData(X=values.astype(np.float64), obs=obs)


def test_sphere_auto_eigendecomposes_a_tall_reference_matching_full_zca_exactly():
    """ZCA is sign-free, so the covariance eigendecomposition and the full SVD must agree to the last digit."""
    from mantispy._core._pca import pca_solver

    assert pca_solver(1000, 20, fallback="full") == "covariance_eigh"  # the fixture is in the tall regime
    auto = mt.pp.sphere(_tall_reference(), method="ZCA", reference="negcon", key_added="s", copy=True)
    full = mt.pp.sphere(
        _tall_reference(), method="ZCA", reference="negcon", key_added="s", svd_solver="full", copy=True
    )
    np.testing.assert_allclose(np.asarray(auto.layers["s"]), np.asarray(full.layers["s"]), rtol=1e-6, atol=1e-6)


def test_sphere_forced_covariance_eigh_pads_a_wide_reference_as_the_full_svd_does():
    """Fewer reference rows than features leave null directions, which both solvers pad with the smallest non-zero singular value."""
    reference = _tall_reference(n=40, n_features=20)
    # Fifteen controls for twenty features; the treated rows reach into the directions the controls do not span.
    reference.obs["Metadata_Control_Type"] = np.where(np.arange(40) < 15, "negcon", "trt")
    full = mt.pp.sphere(reference.copy(), method="ZCA", reference="negcon", svd_solver="full", copy=True)
    eigh = mt.pp.sphere(reference.copy(), method="ZCA", reference="negcon", svd_solver="covariance_eigh", copy=True)
    np.testing.assert_allclose(np.asarray(eigh.X), np.asarray(full.X), rtol=1e-6, atol=1e-6)


def test_sphere_auto_matches_full_pca_up_to_the_sign_of_each_component():
    """PCA leaves the feature basis, so a component may flip sign between solvers, but nothing else moves."""
    auto = mt.pp.sphere(_tall_reference(), method="PCA", reference="negcon", key_added="s", copy=True)
    full = mt.pp.sphere(
        _tall_reference(), method="PCA", reference="negcon", key_added="s", svd_solver="full", copy=True
    )
    a, f = np.asarray(auto.layers["s"]), np.asarray(full.layers["s"])
    correlation = np.array([np.corrcoef(a[:, i], f[:, i])[0, 1] for i in range(a.shape[1])])
    np.testing.assert_allclose(np.abs(correlation), 1.0, atol=1e-6)


def test_tvn_auto_matches_the_full_solver_rotation():
    """The control rotation is fitted with scikit-learn, whose covariance and full solvers are sign-identical."""
    import anndata as ad
    import pandas as pd

    rng = np.random.default_rng(0)
    n, k = 2000, 10
    obs = pd.DataFrame(
        {
            "Metadata_Batch": np.where(np.arange(n) < n // 2, "b0", "b1"),
            "Metadata_Control_Type": np.where(np.arange(n) % 3 == 0, "negcon", "trt"),
        },
        index=[str(index) for index in range(n)],
    )
    adata = ad.AnnData(X=np.zeros((n, 1), dtype=np.float32), obs=obs)
    adata.obsm["X_pca"] = rng.standard_normal((n, k))
    auto = mt.pp.tvn(adata, use_rep="X_pca", key_added="X_tvn", copy=True)
    full = mt.pp.tvn(adata, use_rep="X_pca", key_added="X_tvn", svd_solver="full", copy=True)
    np.testing.assert_allclose(auto.obsm["X_tvn"], full.obsm["X_tvn"], rtol=1e-5, atol=1e-5)


def _tvn_by_hand(adata, epsilon=0.5):
    """TVN written out: centre and scale on the controls, rotate onto their principal components, centre and scale
    each batch on its controls, then CORAL each batch with more controls than components."""
    from scipy.linalg import fractional_matrix_power
    from sklearn.decomposition import PCA

    x = np.asarray(adata.X, dtype=np.float64)
    control = adata.obs["Metadata_Control_Type"].to_numpy() == "negcon"
    batch = adata.obs["Metadata_Batch"].to_numpy()
    x = (x - x[control].mean(axis=0)) / x[control].std(axis=0)
    x = PCA(svd_solver="full").fit(x[control]).transform(x)
    k = x.shape[1]
    for b in np.unique(batch):
        rows, ref = batch == b, (batch == b) & control
        x[rows] = (x[rows] - x[ref].mean(axis=0)) / x[ref].std(axis=0)
    target = fractional_matrix_power(np.cov(x[control], rowvar=False) + epsilon * np.eye(k), 0.5)
    for b in np.unique(batch):
        rows, ref = batch == b, (batch == b) & control
        if ref.sum() > k:
            source = fractional_matrix_power(np.cov(x[ref], rowvar=False) + epsilon * np.eye(k), -0.5)
            x[rows] = x[rows] @ source @ target
    return x


def _thin_out(adata, batch, keep):
    """Keep only ``keep`` controls in ``batch``, relabelling the rest as treated."""
    control = adata.obs["Metadata_Control_Type"].to_numpy() == "negcon"
    rows = np.flatnonzero(control & (adata.obs["Metadata_Batch"].to_numpy() == batch))
    control[rows[keep:]] = False
    adata.obs["Metadata_Control"] = control
    adata.obs["Metadata_Control_Type"] = np.where(control, "negcon", "treatment")


def test_tvn_aligns_every_batch_with_enough_controls_as_written_out():
    adata = _batched(n_batches=3, per_batch=40, n_features=6)
    adata.X = adata.X.astype(np.float64)  # the result keeps the matrix's precision
    mt.pp.tvn(adata, use_rep=None, svd_solver="full")
    np.testing.assert_allclose(adata.obsm["X_tvn"], _tvn_by_hand(adata), rtol=1e-9, atol=1e-9)


def test_tvn_centres_and_scales_a_batch_too_thin_to_align_and_aligns_the_others(caplog):
    """Six components: a batch of four controls spans at most three directions, so CORAL would whiten the rest."""
    adata = _batched(n_batches=3, per_batch=40, n_features=6)
    adata.X = adata.X.astype(np.float64)
    _thin_out(adata, "B2", 4)
    with caplog.at_level(logging.WARNING, logger="scverse.mantispy"):
        mt.pp.tvn(adata, use_rep=None, svd_solver="full")
    assert "1 batch(es) have no more reference rows than the 6 components, so they are centred" in caplog.text
    assert "'B2' (4)" in caplog.text and "'B0'" not in caplog.text
    aligned = adata.obsm["X_tvn"]
    np.testing.assert_allclose(aligned, _tvn_by_hand(adata), rtol=1e-9, atol=1e-9)
    assert np.isfinite(aligned).all() and np.abs(aligned).max() < 50
    thin = (adata.obs["Metadata_Batch"] == "B2").to_numpy() & adata.obs["Metadata_Control"].to_numpy(dtype=bool)
    np.testing.assert_allclose(aligned[thin].mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(aligned[thin].std(axis=0), 1.0, rtol=1e-12)


def test_tvn_with_no_more_controls_than_features_stays_on_the_controls_scale(caplog):
    """Twelve controls in twenty features: the rotation keeps a twelfth direction they do not span, rounding alone.

    Divided by its spread it came out near 1e15, and CORAL then spread it over every component.
    """
    adata = _batched(n_batches=2, per_batch=8, n_features=20)
    with caplog.at_level(logging.INFO, logger="scverse.mantispy"):
        mt.pp.tvn(adata, use_rep=None, epsilon=0.0)
    aligned = adata.obsm["X_tvn"]
    n_controls = int(adata.obs["Metadata_Control"].sum())
    assert aligned.shape == (adata.n_obs, n_controls)
    assert "2 batch(es) have no more reference rows than the 12 components" in caplog.text
    assert re.search(r"1 of 12 dimension\(s\) have no spread among the 6 reference row\(s\) of batch 'B0'", caplog.text)
    assert np.isfinite(aligned).all() and np.abs(aligned).max() < 50
    # The controls hold only rounding there; the treated rows keep their own projection on it, unscaled.
    control = adata.obs["Metadata_Control"].to_numpy(dtype=bool)
    assert np.abs(aligned[control, -1]).max() < 1e-9
