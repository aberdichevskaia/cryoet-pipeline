"""Which artifacts a series' results are, found in the registry by label and lineage.

The lookups every command uses to choose its inputs, and `_report_artifacts`, which
gathers a series' picks, tomogram, template, membranes and CTF fit for its report
pages. Moved out of tomobear.cli on 17 December 2026 so that the results page can
resolve a series without importing the commands, whose backends bring in torch,
scipy and matplotlib: in Munich, on nodes that had not read the environment, the
page's first reading waited 109 and 222 s for them in two measurements, torch alone
141 s in the second (17 December 2026). tomobear.cli imports
these names, so `cli._report_artifacts` and the rest are what they were.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import typer

from tomobear.artifacts import ArtifactRegistry
from tomobear.models import Artifact, ArtifactKind, TiltSeriesManifest
from tomobear.reports.collect import SeriesArtifacts


def _report_artifacts(
    registry: ArtifactRegistry,
    manifest: TiltSeriesManifest,
    *,
    variant: str | None,
) -> SeriesArtifacts:
    """What one series' report pages are drawn from, by the lookups every command uses.

    The picks by label, and the rest through the picks' own lineage, as
    visualize-picks does: picks narrowed by filter-picks carry a label of their
    own that the tomogram they were found in does not. Without picks, the
    tomogram by label, so that a series which stopped early still shows how far
    it got. A lookup that fails becomes a line in the report instead of an
    error, so one ambiguous series does not cost the others their pages.
    """

    problems: list[str] = []

    def attempt(what: str, lookup: Callable[[], Any]) -> Any:
        try:
            return lookup()
        except typer.BadParameter as exc:
            problems.append(f"{what}: {exc.message}")
            return None

    def registered(kind: ArtifactKind) -> bool:
        return any(
            artifact.covers(manifest.tilt_series_id) for artifact in registry.by_kind(kind)
        )

    picks = (
        attempt("picks", lambda: _picks_artifact(registry, manifest, variant=variant))
        if registered(ArtifactKind.PICKS)
        else None
    )
    if picks is not None:
        tomogram = attempt(
            "tomogram",
            lambda: _tomogram_from_picks(registry, picks, manifest, variant=variant),
        )
        templates = _template_from_picks(registry, picks) or attempt(
            "template", lambda: _template_artifacts(registry, manifest, variant=variant)
        )
        segmentations = registry.ancestors_of_kind(picks.id, ArtifactKind.SEGMENTATION)
        segmentation = (
            segmentations[0]
            if len(segmentations) == 1
            else attempt(
                "membranes",
                lambda: _optional_segmentation_artifact(registry, manifest, variant=variant),
            )
        )
    else:
        tomogram = (
            attempt("tomogram", lambda: _tomogram_artifact(registry, manifest, variant=variant))
            if registered(ArtifactKind.TOMOGRAM)
            else None
        )
        templates = attempt(
            "template", lambda: _template_artifacts(registry, manifest, variant=variant)
        )
        segmentation = attempt(
            "membranes",
            lambda: _optional_segmentation_artifact(registry, manifest, variant=variant),
        )
    if (
        segmentation is not None
        and tomogram is not None
        and not registry.descends_from(segmentation.id, tomogram.id)
    ):
        problems.append(
            f"membranes: {segmentation.id} was not segmented from {tomogram.id}, so it is "
            "not drawn over it"
        )
        segmentation = None

    # The fit the tomogram was corrected with, when it was; otherwise the series'
    # fit by label, as picking finds it for CTF weighting.
    fitted = (
        registry.ancestors_of_kind(tomogram.id, ArtifactKind.CTF_MODEL)
        if tomogram is not None
        else []
    )
    ctf_model = fitted[0] if fitted else None
    if ctf_model is None and registered(ArtifactKind.CTF_MODEL):
        ctf_model = attempt(
            "CTF", lambda: _ctf_model_artifact(registry, manifest, variant=variant)
        )
    return SeriesArtifacts(
        manifest=manifest,
        picks=picks,
        tomogram=tomogram,
        template=templates[0] if templates else None,
        template_mask=templates[1] if templates else None,
        segmentation=segmentation,
        ctf_model=ctf_model,
        problems=tuple(problems),
    )


def _ctf_model_artifact(
    registry: ArtifactRegistry,
    manifest: TiltSeriesManifest,
    *,
    backend: str | None = None,
    variant: str | None = None,
    alignment_variant: str | None = None,
) -> Artifact:
    matches = [
        artifact
        for artifact in registry.by_kind(ArtifactKind.CTF_MODEL)
        if artifact.covers(manifest.tilt_series_id)
        and (backend is None or artifact.parameters.get("backend") == backend)
    ]
    if alignment_variant is not None:
        # A lane that aligns on its own fits the CTF on its own aligned stack. The
        # shared fit carries the shared alignment's tilt angles, which correction
        # would refuse, so there is no falling back to it.
        matches = [artifact for artifact in matches if _labelled(artifact, alignment_variant)]
    elif variant is not None and matches:
        labelled = [artifact for artifact in matches if _labelled(artifact, variant)]
        matches = labelled or [artifact for artifact in matches if _label_of(artifact) is None]
    if not matches:
        available = sorted(
            str(artifact.parameters.get("backend"))
            for artifact in registry.by_kind(ArtifactKind.CTF_MODEL)
            if artifact.covers(manifest.tilt_series_id)
        )
        detail = f"; registered estimation backends: {', '.join(available)}" if available else ""
        raise typer.BadParameter(
            f"no CTF model for {manifest.tilt_series_id}"
            f"{f' from backend {backend!r}' if backend else ''}"
            f"{f' with variant {alignment_variant!r}' if alignment_variant else ''}{detail}",
            param_hint="registry",
        )
    if len(matches) > 1:
        backends = ", ".join(
            sorted(str(artifact.parameters.get("backend")) for artifact in matches)
        )
        raise typer.BadParameter(
            f"found {len(matches)} CTF models for {manifest.tilt_series_id}; "
            f"pass --ctf-model-backend to choose one of: {backends}",
            param_hint="registry",
        )
    return matches[0]


def _template_artifacts(
    registry: ArtifactRegistry,
    manifest: TiltSeriesManifest,
    *,
    variant: str | None = None,
) -> tuple[Artifact, Artifact] | None:
    """Return the registered template and its mask, if a pair is present."""

    templates = [
        artifact
        for artifact in registry.by_kind(ArtifactKind.TEMPLATE)
        if artifact.covers(manifest.tilt_series_id)
    ]
    if not templates:
        return None
    template = _select_variant(
        templates,
        what="template",
        tilt_series_id=manifest.tilt_series_id,
        variant=variant,
    )
    masks = [
        artifact
        for artifact in registry.by_kind(ArtifactKind.TEMPLATE_MASK)
        if artifact.parameters.get("template_id") == template.id
    ]
    if len(masks) != 1:
        raise typer.BadParameter(
            f"expected exactly one template mask for {template.id}, found {len(masks)}",
            param_hint="registry",
        )
    return template, masks[0]


def _template_from_picks(
    registry: ArtifactRegistry, picks: Artifact
) -> tuple[Artifact, Artifact] | None:
    """The template and mask these picks were matched with, from their lineage.

    Picks matched against template files given on the command line have none in
    their lineage. They still record the files, and when those are a registered
    template and its mask, under whatever label, that pair is the answer: the
    pick ablation makes its templates under labels of their own, which a lookup
    by the picks' label cannot find.

    None when neither way names exactly one template with exactly one mask, so
    the caller falls back to looking them up by label.
    """

    templates = registry.ancestors_of_kind(picks.id, ArtifactKind.TEMPLATE)
    recorded_mask: Path | None = None
    if not templates:
        recorded = picks.parameters.get("pytom_template_path")
        mask_path = picks.parameters.get("pytom_template_mask_path")
        if not isinstance(recorded, str) or not isinstance(mask_path, str):
            return None
        target = Path(recorded).resolve()
        templates = [
            artifact
            for artifact in registry.by_kind(ArtifactKind.TEMPLATE)
            if artifact.path.resolve() == target
        ]
        recorded_mask = Path(mask_path).resolve()
    if len(templates) != 1:
        return None
    masks = [
        artifact
        for artifact in registry.by_kind(ArtifactKind.TEMPLATE_MASK)
        if artifact.parameters.get("template_id") == templates[0].id
    ]
    if len(masks) != 1:
        return None
    if recorded_mask is not None and masks[0].path.resolve() != recorded_mask:
        # The template's own mask is not the one the match used.
        return None
    return templates[0], masks[0]


def _optional_segmentation_artifact(
    registry: ArtifactRegistry,
    manifest: TiltSeriesManifest,
    *,
    variant: str | None = None,
) -> Artifact | None:
    matches = [
        artifact
        for artifact in registry.by_kind(ArtifactKind.SEGMENTATION)
        if artifact.covers(manifest.tilt_series_id)
    ]
    if not matches:
        return None
    return _select_variant(
        matches,
        what="segmentation",
        tilt_series_id=manifest.tilt_series_id,
        variant=variant,
    )


def _label_of(artifact: Artifact) -> str | None:
    """The lane label this artifact carries, if any.

    New artifacts record it as a field. Ones written before the field existed
    carry it only as the last segment of their id, which cannot be recovered
    without knowing the canonical form — so for those, absence of the field is
    read as "shared" and `_labelled` matches on the id instead.
    """

    return artifact.variant


def _labelled(artifact: Artifact, variant: str) -> bool:
    return artifact.variant == variant or (
        artifact.variant is None and artifact.id.endswith(f":{variant}")
    )


def _select_variant(
    matches: list[Artifact],
    *,
    what: str,
    tilt_series_id: str,
    variant: str | None,
    shared_fallback: bool = False,
) -> Artifact:
    """Narrow a lookup to one artifact, using the variant label when it applies.

    Runs that should coexist rather than replace each other carry a `--variant`
    label. When several candidates remain, the error lists them so the caller can
    see what to pass.

    A label marks where one lane parts from another, so at the parting point the
    inputs are still the shared ones and carry no label yet: requiring them to
    carry it would make the divergence itself impossible to express — labelling
    a rebuild at a different binning would demand a labelled alignment that only
    a labelled rebuild could have produced. So the lookup prefers a labelled
    candidate and otherwise falls back to the unlabelled artifact every lane
    shares. It never falls back to another lane's, so lanes cannot be crossed.

    `shared_fallback` extends that to a lookup carrying no label at all, for the
    artifacts that are shared by design: CTF is fitted on a stack built without a
    label so that any lane can use the model, and the fiducials and the fine
    alignment are the project's own unless a lane aligns on its own beside them
    ([lane] alignment_variant), when its labelled copies must not stop the shared
    lane's unlabelled steps. Everywhere else, several candidates and no label stays
    an error — that refusal is what lets a second reconstruction coexist instead of
    being chosen by accident.
    """

    if variant is not None:
        labelled = [artifact for artifact in matches if _labelled(artifact, variant)]
        matches = labelled or [artifact for artifact in matches if _label_of(artifact) is None]
    elif shared_fallback and len(matches) > 1:
        # Only where an unlabelled lookup means the artifact every lane shares
        # rather than "whichever one exists". Everywhere else two candidates and
        # no label is a real ambiguity, and reporting it is what lets a second
        # reconstruction coexist instead of being picked by accident.
        shared = [artifact for artifact in matches if _label_of(artifact) is None]
        if len(shared) == 1:
            matches = shared
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise typer.BadParameter(
            f"no {what} for {tilt_series_id}"
            + (f" with variant {variant!r}" if variant else ""),
            param_hint="registry",
        )
    available = ", ".join(sorted(artifact.id for artifact in matches))
    raise typer.BadParameter(
        f"found {len(matches)} candidates for {what} of {tilt_series_id}; "
        f"pass --variant to choose one of: {available}",
        param_hint="registry",
    )


def _tomogram_artifact(
    registry: ArtifactRegistry,
    manifest: TiltSeriesManifest,
    *,
    variant: str | None = None,
) -> Artifact:
    matches = [
        artifact
        for artifact in registry.by_kind(ArtifactKind.TOMOGRAM)
        if artifact.covers(manifest.tilt_series_id)
        and artifact.parameters.get("tomogram_branch", "full") == "full"
    ]
    return _select_variant(
        matches,
        what="full tomogram",
        tilt_series_id=manifest.tilt_series_id,
        variant=variant,
    )


def _tomogram_from_picks(
    registry: ArtifactRegistry,
    picks: Artifact,
    manifest: TiltSeriesManifest,
    *,
    variant: str | None = None,
) -> Artifact:
    """The tomogram these picks were found in, from the picks' own record.

    Preferred over a second label-based lookup because the two cannot then
    disagree: extraction crops from the volume the coordinates refer to, and any
    other volume would put every box in the wrong place. Falls back to the label
    only for picks written before the id was recorded.
    """

    recorded = picks.parameters.get("input_tomogram_id")
    if isinstance(recorded, str):
        try:
            return registry.get(recorded)
        except (KeyError, ValueError) as exc:
            raise typer.BadParameter(
                f"{picks.id} was found in tomogram {recorded!r}, which is not in the "
                "registry. The coordinates refer to that volume, and cropping from "
                "another would place every box wrongly",
                param_hint="registry",
            ) from exc
    return _tomogram_artifact(registry, manifest, variant=variant)


def _picks_artifact(
    registry: ArtifactRegistry,
    manifest: TiltSeriesManifest,
    *,
    variant: str | None = None,
) -> Artifact:
    """The picks for this series, narrowed by variant like every other lookup.

    This used to demand exactly one and ignore `--variant`, so the moment a
    second labelled pick list existed for a series — which is what
    `--output-variant` exists to produce — both extraction and the ChimeraX
    export refused, with a count and no way to choose. Labelling an output is
    only useful if something downstream can select by the label.
    """

    matches = [
        artifact
        for artifact in registry.by_kind(ArtifactKind.PICKS)
        if artifact.covers(manifest.tilt_series_id)
    ]
    return _select_variant(
        matches,
        what="picks",
        tilt_series_id=manifest.tilt_series_id,
        variant=variant,
    )
