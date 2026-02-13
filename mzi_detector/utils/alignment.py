"""
Alignment utilities for MZI component detection.
Provides functions to calculate alignment offsets from detected components.
"""

import numpy as np
from typing import Dict, Tuple, Optional


def calculate_alignment_offset(
    detected_centers: Dict[str, dict],
    target_centers: Dict[str, Tuple[float, float]]
) -> Dict[str, Tuple[float, float]]:
    """
    Calculate the offset needed to align detected components to target positions.

    Args:
        detected_centers: Output from get_component_centers()
            Format: {'component_name': {'center': (x, y), 'score': float}}
        target_centers: Target positions for each component
            Format: {'component_name': (target_x, target_y)}

    Returns:
        Dictionary with offset (dx, dy) for each detected component
    """
    offsets = {}

    for component, target_pos in target_centers.items():
        if component in detected_centers:
            detected_pos = detected_centers[component]['center']
            dx = target_pos[0] - detected_pos[0]
            dy = target_pos[1] - detected_pos[1]
            offsets[component] = (dx, dy)

    return offsets


def get_grating_coupler_axis(
    input_coupler_center: Tuple[float, float],
    output_coupler_center: Tuple[float, float]
) -> Tuple[float, np.ndarray]:
    """
    Calculate the angle and direction vector between grating couplers.
    Useful for determining waveguide orientation.

    Args:
        input_coupler_center: (x, y) of input grating coupler
        output_coupler_center: (x, y) of output grating coupler

    Returns:
        Tuple of (angle_degrees, unit_direction_vector)
    """
    dx = output_coupler_center[0] - input_coupler_center[0]
    dy = output_coupler_center[1] - input_coupler_center[1]

    angle = np.degrees(np.arctan2(dy, dx))
    length = np.sqrt(dx**2 + dy**2)

    if length > 0:
        direction = np.array([dx/length, dy/length])
    else:
        direction = np.array([1.0, 0.0])

    return angle, direction


def calculate_fiber_alignment_position(
    coupler_center: Tuple[float, float],
    coupler_bbox: Tuple[float, float, float, float],
    fiber_offset_um: float = 0.0,
    pixel_to_um: float = 1.0
) -> Tuple[float, float]:
    """
    Calculate the optimal fiber alignment position above a grating coupler.

    Args:
        coupler_center: Center of the detected grating coupler
        coupler_bbox: Bounding box (x1, y1, x2, y2) of the coupler
        fiber_offset_um: Offset from center in micrometers
        pixel_to_um: Conversion factor from pixels to micrometers

    Returns:
        Optimal fiber position (x, y) in pixels
    """
    cx, cy = coupler_center
    offset_px = fiber_offset_um / pixel_to_um

    return (cx + offset_px, cy)


def validate_detection(
    predictions: Dict,
    required_components: list = None,
    min_confidence: float = 0.7
) -> Tuple[bool, list]:
    """
    Validate that all required components are detected with sufficient confidence.

    Args:
        predictions: Output from inference predict()
        required_components: List of required component names
        min_confidence: Minimum confidence threshold

    Returns:
        Tuple of (is_valid, list of missing/low-confidence components)
    """
    if required_components is None:
        required_components = ['heating_pad', 'input_grating_coupler', 'output_grating_coupler']

    detected = {}
    for name, score in zip(predictions['class_names'], predictions['scores']):
        if name not in detected or score > detected[name]:
            detected[name] = score

    issues = []
    for component in required_components:
        if component not in detected:
            issues.append(f"Missing: {component}")
        elif detected[component] < min_confidence:
            issues.append(f"Low confidence ({detected[component]:.2f}): {component}")

    return len(issues) == 0, issues


class AlignmentController:
    """
    Controller class for automated alignment using detected MZI components.
    """

    def __init__(self, pixel_to_um: float = 1.0):
        """
        Args:
            pixel_to_um: Conversion factor from pixels to micrometers
        """
        self.pixel_to_um = pixel_to_um
        self.reference_positions = {}

    def set_reference_positions(self, component_centers: Dict[str, dict]):
        """Store reference positions from a good alignment."""
        self.reference_positions = {
            name: info['center']
            for name, info in component_centers.items()
        }

    def calculate_correction(
        self,
        current_centers: Dict[str, dict],
        component: str = 'input_grating_coupler'
    ) -> Optional[Tuple[float, float]]:
        """
        Calculate correction needed to return to reference position.

        Args:
            current_centers: Currently detected component centers
            component: Which component to use for alignment

        Returns:
            (dx_um, dy_um) correction in micrometers, or None if not possible
        """
        if component not in self.reference_positions:
            return None
        if component not in current_centers:
            return None

        ref_pos = self.reference_positions[component]
        curr_pos = current_centers[component]['center']

        dx_px = ref_pos[0] - curr_pos[0]
        dy_px = ref_pos[1] - curr_pos[1]

        return (dx_px * self.pixel_to_um, dy_px * self.pixel_to_um)
