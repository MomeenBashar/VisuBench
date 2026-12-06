"""Independent OpenCV + NumPy visual verifier for bar-chart counterfactual pairs.

STRICT ISOLATION PRINCIPLE:
This module NEVER imports generator/mutator code and NEVER receives BarChartSpec,
numeric bar values, y_max, or renderer coordinates. It inspects ONLY the rendered
PNG pixels alongside the public question/category contract to independently derive
ground-truth answers and verify single-bar counterfactual integrity.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from visubench.config import (
    VERIFIER_BASELINE_TOLERANCE_PX,
    VERIFIER_MIN_BAR_HEIGHT_PX,
    VERIFIER_MIN_MARGIN_PX,
    VERIFIER_MIN_MUTATION_DELTA_PX,
    VERIFIER_MIN_SATURATION,
    VERIFIER_MIN_VALUE,
    VERIFIER_UNCHANGED_BAR_TOLERANCE_PX,
)
from visubench.schemas import (
    DetectedBarPixelInfo,
    PublicVerificationContract,
    QuestionType,
    VerificationCheckResult,
    VerificationReport,
    VerificationStatus,
)


def _extract_bars_from_pixels(
    bgr_img: np.ndarray,
) -> tuple[list[tuple[int, int, int, int, float]], np.ndarray]:
    """Detect saturated rectangular bars purely from BGR pixel data.

    Returns:
        Sorted list of (x, y, w, h, solidity) left-to-right, and the binary mask.
    """
    hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    mask = ((sat >= VERIFIER_MIN_SATURATION) & (val >= VERIFIER_MIN_VALUE)).astype(np.uint8) * 255

    # Clean anti-aliasing specks while preserving crisp vertical edges
    kernel_open = np.ones((3, 3), dtype=np.uint8)
    kernel_close = np.ones((5, 5), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bars: list[tuple[int, int, int, int, float]] = []

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w < 18 or h < VERIFIER_MIN_BAR_HEIGHT_PX:
            continue
        area = cv2.contourArea(cnt)
        rect_area = float(w * h)
        solidity = area / rect_area if rect_area > 0 else 0.0
        # Bars must be clean solid rectangles (rejects corrupted/broken shapes)
        if solidity < 0.80:
            continue
        bars.append((x, y, w, h, solidity))

    bars.sort(key=lambda b: b[0])
    return bars, mask


def _build_bar_infos(
    raw_bars: list[tuple[int, int, int, int, float]],
    categories: list[str],
) -> list[DetectedBarPixelInfo]:
    if not raw_bars:
        return []
    max_h = max(b[3] for b in raw_bars) or 1
    infos: list[DetectedBarPixelInfo] = []
    for idx, (x, y, w, h, _sol) in enumerate(raw_bars):
        cat = categories[idx] if idx < len(categories) else f"bar_{idx}"
        infos.append(
            DetectedBarPixelInfo(
                category=cat,
                x=int(x),
                y=int(y),
                width=int(w),
                height_px=int(h),
                bottom_y=int(y + h),
                relative_height=round(h / max_h, 4),
            )
        )
    return infos


def _check_bar_geometry(
    bars: list[DetectedBarPixelInfo],
    expected_count: int,
    label: str,
) -> tuple[bool, str]:
    if len(bars) != expected_count:
        return (
            False,
            f"{label}: detected {len(bars)} bars in pixels, expected {expected_count}.",
        )

    bottoms = [b.bottom_y for b in bars]
    baseline_spread = max(bottoms) - min(bottoms)
    if baseline_spread > VERIFIER_BASELINE_TOLERANCE_PX:
        return (
            False,
            f"{label}: inconsistent bar baselines (spread={baseline_spread}px > {VERIFIER_BASELINE_TOLERANCE_PX}px).",
        )

    widths = [b.width for b in bars]
    width_spread = max(widths) - min(widths)
    if width_spread > 8:
        return (
            False,
            f"{label}: non-uniform bar widths detected (spread={width_spread}px).",
        )

    for i in range(len(bars) - 1):
        if bars[i].x + bars[i].width >= bars[i + 1].x:
            return (
                False,
                f"{label}: overlapping bars detected between '{bars[i].category}' and '{bars[i + 1].category}'.",
            )

    min_h = min(b.height_px for b in bars)
    if min_h < VERIFIER_MIN_BAR_HEIGHT_PX:
        return (
            False,
            f"{label}: minimum bar height {min_h}px is below visibility threshold {VERIFIER_MIN_BAR_HEIGHT_PX}px.",
        )

    return (
        True,
        f"{label}: {len(bars)} clean bars aligned (baseline spread={baseline_spread}px, min_h={min_h}px).",
    )


def _derive_answer_from_heights(
    bars: list[DetectedBarPixelInfo],
    question_type: QuestionType,
    comparison_pair: tuple[str, str] | None,
) -> tuple[str | None, int | None, str]:
    """Independently compute ground-truth answer and visual pixel margin."""
    by_cat = {b.category: b for b in bars}

    if question_type == QuestionType.MAXIMUM:
        ranked = sorted(bars, key=lambda b: b.height_px, reverse=True)
        winner = ranked[0]
        runner_up = ranked[1]
        margin = winner.height_px - runner_up.height_px
        return (
            winner.category,
            margin,
            f"Tallest detected bar is '{winner.category}' ({winner.height_px}px) vs runner-up '{runner_up.category}' ({runner_up.height_px}px), margin={margin}px.",
        )

    if question_type == QuestionType.MINIMUM:
        ranked = sorted(bars, key=lambda b: b.height_px)
        winner = ranked[0]
        runner_up = ranked[1]
        margin = runner_up.height_px - winner.height_px
        return (
            winner.category,
            margin,
            f"Shortest detected bar is '{winner.category}' ({winner.height_px}px) vs second-shortest '{runner_up.category}' ({runner_up.height_px}px), margin={margin}px.",
        )

    if question_type == QuestionType.COMPARISON:
        if not comparison_pair or len(comparison_pair) != 2:
            return None, None, "Missing comparison_pair in public contract."
        cat_a, cat_b = comparison_pair
        if cat_a not in by_cat or cat_b not in by_cat:
            return None, None, f"Comparison categories {comparison_pair} not detected in chart."
        ha = by_cat[cat_a].height_px
        hb = by_cat[cat_b].height_px
        margin = abs(ha - hb)
        winner = cat_a if ha > hb else cat_b
        return (
            winner,
            margin,
            f"Comparison '{cat_a}' ({ha}px) vs '{cat_b}' ({hb}px) -> taller is '{winner}' (margin={margin}px).",
        )

    return None, None, f"Unsupported question type: {question_type}"


def _render_proof_image(
    base_img: np.ndarray,
    cf_img: np.ndarray,
    base_bars: list[DetectedBarPixelInfo],
    cf_bars: list[DetectedBarPixelInfo],
    derived_base: str | None,
    derived_cf: str | None,
    mutated_cat: str | None,
    output_path: Path,
) -> Path:
    """Create a 3-panel visual verification proof: Base CV | Counterfactual CV | Pixel Diff."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    panel_base = base_img.copy()
    panel_cf = cf_img.copy()

    for b in base_bars:
        is_ans = b.category == derived_base
        color = (22, 163, 74) if is_ans else (37, 99, 235)  # BGR green vs blue
        thickness = 3 if is_ans else 2
        cv2.rectangle(panel_base, (b.x, b.y), (b.x + b.width, b.bottom_y), color, thickness)
        tag = f"{b.height_px}px" + (" *" if is_ans else "")
        cv2.putText(
            panel_base,
            tag,
            (b.x, max(22, b.y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )

    base_h_map = {b.category: b.height_px for b in base_bars}
    for b in cf_bars:
        is_ans = b.category == derived_cf
        is_mut = b.category == mutated_cat
        if is_mut:
            color = (180, 0, 220)  # magenta highlight for mutated bar
        elif is_ans:
            color = (22, 163, 74)
        else:
            color = (37, 99, 235)
        thickness = 3 if (is_ans or is_mut) else 2
        cv2.rectangle(panel_cf, (b.x, b.y), (b.x + b.width, b.bottom_y), color, thickness)
        dh = b.height_px - base_h_map.get(b.category, b.height_px)
        delta_txt = f" ({dh:+d}px)" if abs(dh) >= VERIFIER_MIN_MUTATION_DELTA_PX else ""
        tag = f"{b.height_px}px{delta_txt}" + (" *" if is_ans else "")
        cv2.putText(
            panel_cf,
            tag,
            (max(4, b.x - 8), max(22, b.y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            color,
            2,
            cv2.LINE_AA,
        )

    # Pixel-diff heatmap panel
    diff = cv2.absdiff(base_img, cf_img)
    diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    changed_mask = diff_gray > 18
    panel_diff = (base_img.astype(np.float32) * 0.35 + 165.0).clip(0, 255).astype(np.uint8)
    panel_diff[changed_mask] = (40, 40, 235)  # vivid red on changed pixels

    # Add concise panel headers
    def _banner(img: np.ndarray, title: str) -> np.ndarray:
        h, w = img.shape[:2]
        banner = np.full((38, w, 3), (24, 24, 27), dtype=np.uint8)
        cv2.putText(
            banner,
            title,
            (14, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.68,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        return np.vstack([banner, img])

    p1 = _banner(panel_base, f"CV Base Proof (Derived: {derived_base or 'N/A'})")
    p2 = _banner(panel_cf, f"CV Counterfactual Proof (Derived: {derived_cf or 'N/A'})")
    p3 = _banner(panel_diff, f"Pixel Diff Isolation (Mutated: {mutated_cat or 'INVALID'})")

    # Resize each panel for a crisp horizontal triptych
    target_w = 540
    scale = target_w / p1.shape[1]
    target_h = int(round(p1.shape[0] * scale))
    panels = [cv2.resize(p, (target_w, target_h), interpolation=cv2.INTER_AREA) for p in (p1, p2, p3)]
    sep = np.full((target_h, 6, 3), (229, 231, 235), dtype=np.uint8)
    triptych = np.hstack([panels[0], sep, panels[1], sep, panels[2]])

    cv2.imwrite(str(output_path), triptych)
    return output_path


def verify_bar_chart_pair(
    contract: PublicVerificationContract,
    proof_output_path: Path | None = None,
) -> VerificationReport:
    """Independently verify a Base + Counterfactual bar chart pair from pixels alone."""
    checks: list[VerificationCheckResult] = []
    rejections: list[str] = []

    base_path = Path(contract.base_image_path)
    cf_path = Path(contract.cf_image_path)

    base_img = cv2.imread(str(base_path))
    cf_img = cv2.imread(str(cf_path))

    if base_img is None or cf_img is None:
        reason = f"Failed to load images: base_exists={base_path.exists()}, cf_exists={cf_path.exists()}."
        checks.append(VerificationCheckResult(name="image_load", passed=False, detail=reason))
        return VerificationReport(
            status=VerificationStatus.REJECTED,
            passed=False,
            checks=checks,
            rejection_reasons=[reason],
        )

    if base_img.shape != cf_img.shape:
        reason = f"Image dimensions mismatch: base={base_img.shape}, cf={cf_img.shape}."
        checks.append(VerificationCheckResult(name="image_dimensions", passed=False, detail=reason))
        return VerificationReport(
            status=VerificationStatus.REJECTED,
            passed=False,
            checks=checks,
            rejection_reasons=[reason],
        )

    checks.append(
        VerificationCheckResult(
            name="image_load",
            passed=True,
            detail=f"Loaded matching RGB canvases ({base_img.shape[1]}x{base_img.shape[0]}).",
        )
    )

    raw_base, _ = _extract_bars_from_pixels(base_img)
    raw_cf, _ = _extract_bars_from_pixels(cf_img)

    base_bars = _build_bar_infos(raw_base, contract.categories)
    cf_bars = _build_bar_infos(raw_cf, contract.categories)

    # 1. Geometry & bar count checks
    expected_n = len(contract.categories)
    ok_base_geom, msg_base_geom = _check_bar_geometry(base_bars, expected_n, "Base")
    ok_cf_geom, msg_cf_geom = _check_bar_geometry(cf_bars, expected_n, "Counterfactual")
    checks.append(VerificationCheckResult(name="base_geometry", passed=ok_base_geom, detail=msg_base_geom))
    checks.append(VerificationCheckResult(name="cf_geometry", passed=ok_cf_geom, detail=msg_cf_geom))

    if not ok_base_geom:
        rejections.append(msg_base_geom)
    if not ok_cf_geom:
        rejections.append(msg_cf_geom)

    if not (ok_base_geom and ok_cf_geom):
        return VerificationReport(
            status=VerificationStatus.REJECTED,
            passed=False,
            detected_bar_count_base=len(base_bars),
            detected_bar_count_cf=len(cf_bars),
            base_bars=base_bars,
            cf_bars=cf_bars,
            checks=checks,
            rejection_reasons=rejections,
        )

    # 2. Independent ground-truth derivation on Base and Counterfactual
    derived_base, base_margin, base_detail = _derive_answer_from_heights(
        base_bars, contract.question_type, contract.comparison_pair
    )
    derived_cf, cf_margin, cf_detail = _derive_answer_from_heights(
        cf_bars, contract.question_type, contract.comparison_pair
    )

    base_margin_ok = base_margin is not None and base_margin >= VERIFIER_MIN_MARGIN_PX
    cf_margin_ok = cf_margin is not None and cf_margin >= VERIFIER_MIN_MARGIN_PX

    base_answer_ok = (derived_base == contract.claimed_base_answer) and base_margin_ok
    cf_answer_ok = (derived_cf == contract.claimed_cf_answer) and cf_margin_ok

    checks.append(
        VerificationCheckResult(
            name="base_ground_truth",
            passed=base_answer_ok,
            detail=f"{base_detail} Claimed='{contract.claimed_base_answer}'.",
        )
    )
    checks.append(
        VerificationCheckResult(
            name="cf_ground_truth",
            passed=cf_answer_ok,
            detail=f"{cf_detail} Claimed='{contract.claimed_cf_answer}'.",
        )
    )

    if not base_answer_ok:
        rejections.append(
            f"Base ground-truth mismatch or low margin: derived='{derived_base}' (margin={base_margin}px), claimed='{contract.claimed_base_answer}'."
        )
    if not cf_answer_ok:
        rejections.append(
            f"Counterfactual ground-truth mismatch or low margin: derived='{derived_cf}' (margin={cf_margin}px), claimed='{contract.claimed_cf_answer}'."
        )

    # 3. Single-bar counterfactual mutation isolation check (height deltas + full-image pixel diff)
    height_deltas: dict[str, int] = {}
    significantly_changed: list[str] = []
    ambiguous_drift: list[str] = []

    for b_bar, c_bar in zip(base_bars, cf_bars):
        dh = c_bar.height_px - b_bar.height_px
        height_deltas[b_bar.category] = dh
        if abs(dh) >= VERIFIER_MIN_MUTATION_DELTA_PX:
            significantly_changed.append(b_bar.category)
        elif abs(dh) > VERIFIER_UNCHANGED_BAR_TOLERANCE_PX:
            ambiguous_drift.append(f"{b_bar.category} ({dh:+d}px)")

    detected_mutated = significantly_changed[0] if len(significantly_changed) == 1 else None
    single_bar_height_ok = (
        len(significantly_changed) == 1
        and len(ambiguous_drift) == 0
        and detected_mutated == contract.expected_mutated_category
    )

    # Pixel-level localization check across the full PNG
    diff = cv2.absdiff(base_img, cf_img)
    diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    changed_mask = diff_gray > 18
    total_changed_px = int(np.count_nonzero(changed_mask))
    total_px = int(diff_gray.size)
    changed_ratio = round(total_changed_px / total_px, 5) if total_px > 0 else 0.0

    localized_ratio = 0.0
    if detected_mutated is not None and total_changed_px > 0:
        mut_idx = contract.categories.index(detected_mutated)
        mb = base_bars[mut_idx]
        mc = cf_bars[mut_idx]
        pad_x = 12
        pad_y = 12
        x0 = max(0, min(mb.x, mc.x) - pad_x)
        x1 = min(base_img.shape[1], max(mb.x + mb.width, mc.x + mc.width) + pad_x)
        y0 = max(0, min(mb.y, mc.y) - pad_y)
        y1 = min(base_img.shape[0], max(mb.bottom_y, mc.bottom_y) + pad_y)
        in_col_changed = int(np.count_nonzero(changed_mask[y0:y1, x0:x1]))
        localized_ratio = in_col_changed / total_changed_px

    pixel_isolation_ok = total_changed_px >= 100 and localized_ratio >= 0.90
    single_bar_ok = single_bar_height_ok and pixel_isolation_ok

    checks.append(
        VerificationCheckResult(
            name="single_bar_mutation",
            passed=single_bar_ok,
            detail=(
                f"Changed bars={significantly_changed}, drift={ambiguous_drift}, "
                f"expected='{contract.expected_mutated_category}', "
                f"pixel_localization={localized_ratio:.1%} ({total_changed_px} changed px)."
            ),
        )
    )

    if not single_bar_height_ok:
        rejections.append(
            f"Single-bar mutation check failed: significantly_changed={significantly_changed}, "
            f"ambiguous_drift={ambiguous_drift}, expected='{contract.expected_mutated_category}'."
        )
    if not pixel_isolation_ok:
        rejections.append(
            f"Pixel-diff localization failed: only {localized_ratio:.1%} of {total_changed_px} changed pixels were inside mutated bar column."
        )

    passed = len(rejections) == 0

    saved_proof: str | None = None
    if proof_output_path is not None:
        _render_proof_image(
            base_img=base_img,
            cf_img=cf_img,
            base_bars=base_bars,
            cf_bars=cf_bars,
            derived_base=derived_base,
            derived_cf=derived_cf,
            mutated_cat=detected_mutated,
            output_path=proof_output_path,
        )
        saved_proof = str(proof_output_path)

    return VerificationReport(
        status=VerificationStatus.PASSED if passed else VerificationStatus.REJECTED,
        passed=passed,
        independently_derived_base_answer=derived_base,
        independently_derived_cf_answer=derived_cf,
        base_answer_verified=base_answer_ok,
        cf_answer_verified=cf_answer_ok,
        single_bar_mutation_verified=single_bar_ok,
        detected_mutated_category=detected_mutated,
        detected_bar_count_base=len(base_bars),
        detected_bar_count_cf=len(cf_bars),
        base_bars=base_bars,
        cf_bars=cf_bars,
        height_deltas_px=height_deltas,
        base_margin_px=base_margin,
        cf_margin_px=cf_margin,
        diff_changed_ratio=changed_ratio,
        checks=checks,
        rejection_reasons=rejections,
        proof_image_path=saved_proof,
    )

