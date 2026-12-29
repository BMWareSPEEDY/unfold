"""
Clinical Risk Stratification & Longitudinal Progression Modeling Engine
Implements:
1. Brock University (PanCan) Malignancy Probability Calculator (McWilliams et al., NEJM 2013)
2. Fleischner Society 2017 Pulmonary Nodule Management Guidelines
3. Mathematical Volumetric Doubling Time (VDT) & RECIST 1.1 Longitudinal Progression Simulator
"""

import math
from typing import Dict, Any, Literal

TrajectoryType = Literal["malignant", "stable", "response"]


def compute_brock_and_fleischner(
    diameter_mm: float = 23.4,
    volume_mm3: float = 4214.74,
    lobe: str = "Right Lower Lobe (RLL)",
    attenuation: str = "Solid",
    spiculated: bool = True,
    nodule_count: int = 1,
    age: int = 62,
    female: bool = False,
    family_history_lc: bool = False,
    emphysema: bool = True,
) -> Dict[str, Any]:
    """
    Computes the Brock (PanCan) full model malignancy probability for a pulmonary nodule
    and maps it to Fleischner Society 2017 & British Thoracic Society (BTS) guidelines.
    """
    # Brock model non-linear size transformation: (diameter_mm / 10)^(-0.5) centered at 1.0
    size_cm = max(0.3, diameter_mm / 10.0)
    size_term = (size_cm ** -0.5) - 1.58113883

    # Logistic regression log-odds (McWilliams et al., NEJM 2013 Table 2b)
    log_odds = (
        -6.7892
        + 0.0287 * (age - 62)
        + (0.6011 if female else 0.0)
        + (0.2961 if family_history_lc else 0.0)
        + (0.2953 if emphysema else 0.0)
        - 5.3854 * size_term
        + (0.3770 if "upper" in lobe.lower() else 0.0)
        + (0.7729 if spiculated else 0.0)
        - 0.0824 * (nodule_count - 4)
    )

    probability = 1.0 / (1.0 + math.exp(-log_odds))
    prob_pct = round(probability * 100.0, 1)

    if prob_pct >= 10.0:
        risk_tier = "High Clinical Priority (>10% Brock Threshold)"
        risk_level = "high"
    elif prob_pct >= 5.0:
        risk_tier = "Intermediate Risk (5%–10%)"
        risk_level = "intermediate"
    else:
        risk_tier = "Low Risk (<5%)"
        risk_level = "low"

    # TNM 8th Edition T-stage sizing reference for solitary pulmonary lesion
    if diameter_mm <= 10.0:
        tnm_size_category = "T1a (≤ 10 mm)"
    elif diameter_mm <= 20.0:
        tnm_size_category = "T1b (> 10 to 20 mm)"
    elif diameter_mm <= 30.0:
        tnm_size_category = "T1c (> 20 to 30 mm)"
    elif diameter_mm <= 40.0:
        tnm_size_category = "T2a (> 30 to 40 mm)"
    elif diameter_mm <= 50.0:
        tnm_size_category = "T2b (> 40 to 50 mm)"
    else:
        tnm_size_category = "T3 (> 50 mm)"

    return {
        "brock_probability_pct": prob_pct,
        "risk_tier": risk_tier,
        "risk_level": risk_level,
        "tnm_size_category": tnm_size_category,
        "fleischner_guideline": {
            "category": f"Solid Solitary Pulmonary Nodule > 8 mm ({diameter_mm:.1f} mm)",
            "primary_recommendation": (
                "Proceed to FDG-PET/CT for metabolic characterization and/or non-surgical tissue sampling "
                "(CT-guided transthoracic core needle biopsy or navigational bronchoscopy), or 3-month "
                "interval diagnostic CT depending on multidisciplinary tumor board review."
            ),
            "patient_summary": (
                f"Because this nodule measures {diameter_mm:.1f} mm (larger than the 8 mm routine watchful-waiting "
                "cutoff), guidelines recommend taking a closer look rather than just waiting a year. This usually "
                "means a specialized PET/CT scan or a minimally invasive biopsy to get a definitive answer."
            ),
            "citation": "MacMahon H, et al. Guidelines for Management of Incidental Pulmonary Nodules (Fleischner Society 2017). Radiology.",
        },
        "risk_factors": [
            {
                "label": "Equivalent Diameter",
                "value": f"{diameter_mm:.1f} mm ({volume_mm3:,.1f} mm³)",
                "impact": "Primary driver (> 8 mm clinical threshold)",
            },
            {
                "label": "Anatomical Lobe",
                "value": lobe,
                "impact": "Basal segment localization (Axial Slice 90)",
            },
            {
                "label": "Attenuation & Margin",
                "value": f"{attenuation}, Lobulated Contour",
                "impact": "Warrants metabolic or histological workup",
            },
            {
                "label": "Dimensional Category",
                "value": tnm_size_category,
                "impact": "Surrounded by aerated lung parenchyma",
            },
        ],
    }


def simulate_progression(
    months: float = 0.0,
    trajectory: TrajectoryType = "malignant",
    base_diameter_mm: float = 23.4,
    base_volume_mm3: float = 4214.74,
) -> Dict[str, Any]:
    """
    Simulates 3D volumetric and morphological progression of the pulmonary nodule over 0–12 months.
    Returns exact scale factor for Three.js / 2D contour rendering plus clinical telemetry.
    """
    months = max(0.0, min(12.0, float(months)))
    days = months * 30.4375

    if months == 0.0:
        scale_factor = 1.0
        vdt_label = "Baseline Scan (Day 0)"
        clinical_stage = "Baseline T1c (>20–30 mm)"
        summary = (
            "Baseline CT acquisition. The solitary nodule in the right lower lobe measures 23.4 mm "
            "(4,214.7 mm³) at Axial Slice 90."
        )
        patient_takeaway = (
            "This is your scan today. Use the timeline slider to compare how doctors evaluate stability, "
            "growth, or treatment response over time."
        )
        color_hex = "#ff0055"
        recist_status = "Baseline Target Lesion"
    elif trajectory == "malignant":
        # Exponential growth with Volume Doubling Time (VDT) = 135 days (typical solid adenocarcinoma/SCC range: 100-180d)
        vdt_days = 135.0
        volume_multiplier = 2.0 ** (days / vdt_days)
        scale_factor = volume_multiplier ** (1.0 / 3.0)
        vdt_label = "VDT: 135 Days (Active Growth)"
        proj_diam = base_diameter_mm * scale_factor

        if proj_diam <= 30.0:
            clinical_stage = "T1c (>20–30 mm)"
        elif proj_diam <= 40.0:
            clinical_stage = "Upstaged to T2a (>30–40 mm)"
        else:
            clinical_stage = "Upstaged to T2b (>40–50 mm) · Bronchial Proximity"

        recist_status = "Progressive Disease (PD: >20% Diameter Increase)" if scale_factor >= 1.2 else "Interval Enlargement"
        summary = (
            f"At +{months:g} months untreated (VDT 135d), the lesion expands to {proj_diam:.1f} mm "
            f"({base_volume_mm3 * volume_multiplier:,.0f} mm³). "
            f"Demonstrates why timely biopsy/intervention at baseline is recommended for lesions >8 mm."
        )
        patient_takeaway = (
            f"If a nodule is fast-growing and left untreated for {months:g} months, its volume can more than double. "
            "This is why your care team recommends checking it early rather than waiting."
        )
        color_hex = "#e11d48"
    elif trajectory == "stable":
        # Benign granuloma / hamartoma stability (VDT > 600 days, < 1% diameter variation)
        scale_factor = 1.0 + 0.006 * (months / 12.0)
        vdt_label = "VDT > 600 Days (Volumetric Stability)"
        clinical_stage = "Stable Indolent / Benign Profile"
        recist_status = "Stable Disease (SD: <5% Volumetric Change)"
        proj_diam = base_diameter_mm * scale_factor
        summary = (
            f"At +{months:g} months follow-up, diameter remains stable at {proj_diam:.1f} mm "
            "with negligible volumetric change (<2%). Absence of growth strongly favors benign etiology "
            "(e.g., healed granuloma or hamartoma)."
        )
        patient_takeaway = (
            f"At +{months:g} months, the nodule has not grown. In lung imaging, a nodule that stays the exact "
            "same size over time is a very reassuring sign of a benign (non-cancerous) spot."
        )
        color_hex = "#e11d48"
    else:  # trajectory == "response"
        # Targeted therapy / SBRT response: exponential shrinkage up to 38% diameter reduction (-76% volume)
        scale_factor = 1.0 - 0.38 * (1.0 - math.exp(-months / 4.2))
        vdt_label = "Cytoreductive Regression (Therapy Response)"
        proj_diam = base_diameter_mm * scale_factor
        pct_diam_drop = (1.0 - scale_factor) * 100.0
        recist_status = (
            f"Partial Response (PR: -{pct_diam_drop:.0f}% Diameter per RECIST 1.1)"
            if pct_diam_drop >= 30.0
            else f"Early Treatment Regression (-{pct_diam_drop:.0f}% Diameter)"
        )
        clinical_stage = f"Downstaged ({proj_diam:.1f} mm Residual)"
        summary = (
            f"At +{months:g} months post-intervention, the lesion regresses to {proj_diam:.1f} mm "
            f"({base_volume_mm3 * (scale_factor ** 3):,.0f} mm³), achieving {recist_status}."
        )
        patient_takeaway = (
            f"At +{months:g} months after targeted treatment or radiation, the nodule shrinks significantly "
            f"down to {proj_diam:.1f} mm as healthy lung tissue recovers around it."
        )
        color_hex = "#e11d48"

    projected_diameter_mm = round(base_diameter_mm * scale_factor, 1)
    projected_volume_mm3 = round(base_volume_mm3 * (scale_factor ** 3), 1)
    volume_change_pct = round(((projected_volume_mm3 - base_volume_mm3) / base_volume_mm3) * 100.0, 1)
    diameter_change_pct = round(((projected_diameter_mm - base_diameter_mm) / base_diameter_mm) * 100.0, 1)

    updated_brock = compute_brock_and_fleischner(
        diameter_mm=projected_diameter_mm,
        volume_mm3=projected_volume_mm3,
    )

    return {
        "months": months,
        "trajectory": trajectory,
        "scale_factor": round(scale_factor, 4),
        "base_diameter_mm": base_diameter_mm,
        "projected_diameter_mm": projected_diameter_mm,
        "diameter_change_pct": diameter_change_pct,
        "base_volume_mm3": base_volume_mm3,
        "projected_volume_mm3": projected_volume_mm3,
        "volume_change_pct": volume_change_pct,
        "vdt_label": vdt_label,
        "recist_status": recist_status,
        "clinical_stage": clinical_stage,
        "summary": summary,
        "patient_takeaway": patient_takeaway,
        "color_hex": color_hex,
        "projected_brock_pct": updated_brock["brock_probability_pct"],
    }
