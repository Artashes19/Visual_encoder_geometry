"""
Chunk extraction utilities for 2D ray tracing.

Extracts subsegments of a ray path based on arc length intervals,
useful for creating input channels in the U-Net experiment.
"""

import numpy as np
from typing import List, Tuple, Optional


def compute_cumulative_arclength(segments: List[np.ndarray]) -> np.ndarray:
    """
    Compute cumulative arc length along a piecewise-linear path.
    
    Args:
        segments: List of segments, each shape (2, 2) as [[x0, y0], [x1, y1]]
        
    Returns:
        Array of cumulative arc lengths at each segment endpoint.
        Shape (n_segments + 1,), where [0] = 0 and [i+1] = cumulative length
        up to end of segment i.
    """
    n = len(segments)
    cumulative = np.zeros(n + 1, dtype=np.float64)
    
    for i, seg in enumerate(segments):
        length = np.linalg.norm(seg[1] - seg[0])
        cumulative[i + 1] = cumulative[i] + length
    
    return cumulative


def extract_subsegment_at_arclength(
    segments: List[np.ndarray],
    cumulative: np.ndarray,
    s_start: float,
    s_end: float,
) -> List[np.ndarray]:
    """
    Extract the subsegment(s) of a path within an arc length interval.
    
    Args:
        segments: List of segments, each shape (2, 2)
        cumulative: Cumulative arc lengths from compute_cumulative_arclength
        s_start: Start of arc length interval
        s_end: End of arc length interval
        
    Returns:
        List of segments within the interval. May split original segments
        if the interval boundaries fall within a segment.
    """
    if s_start >= s_end:
        return []
    
    total_length = cumulative[-1]
    
    # Clamp to valid range
    s_start = max(0.0, s_start)
    s_end = min(total_length, s_end)
    
    if s_start >= s_end:
        return []
    
    result: List[np.ndarray] = []
    
    for i, seg in enumerate(segments):
        seg_start_s = cumulative[i]
        seg_end_s = cumulative[i + 1]
        seg_length = seg_end_s - seg_start_s
        
        if seg_length < 1e-9:
            # Degenerate segment, skip
            continue
        
        # Check if this segment overlaps with [s_start, s_end]
        if seg_end_s <= s_start:
            # Segment ends before our interval starts
            continue
        if seg_start_s >= s_end:
            # Segment starts after our interval ends
            break
        
        # Compute the portion of this segment within the interval
        # Convert s_start/s_end to local segment parameters [0, 1]
        local_start = max(0.0, (s_start - seg_start_s) / seg_length)
        local_end = min(1.0, (s_end - seg_start_s) / seg_length)
        
        if local_start >= local_end:
            continue
        
        # Interpolate to get the subsegment endpoints
        p0 = seg[0] + local_start * (seg[1] - seg[0])
        p1 = seg[0] + local_end * (seg[1] - seg[0])
        
        subseg = np.array([p0, p1], dtype=np.float64)
        result.append(subseg)
    
    return result


def sample_ray_chunks(
    segments: List[np.ndarray],
    chunk_length: float,
    gap: float,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """
    Extract two short sub-paths ("chunks") from a ray path.
    
    The chunks are:
    - Chunk t0: from arc length s=0 to s=chunk_length
    - Chunk t1: from arc length s=chunk_length+gap to s=2*chunk_length+gap
    
    These are useful as input channels for the U-Net, representing
    the "before" portion and the "after" portion of the path.
    
    Args:
        segments: List of segments composing the full ray path
        chunk_length: Length of each chunk in pixels
        gap: Gap between the two chunks in pixels
        
    Returns:
        Tuple of (chunk_t0, chunk_t1):
        - chunk_t0: List of segments for the first chunk
        - chunk_t1: List of segments for the second chunk
        
        Either list may be empty if the path is too short.
    """
    if not segments:
        return [], []
    
    # Compute cumulative arc length
    cumulative = compute_cumulative_arclength(segments)
    
    # Extract chunk t0: [0, chunk_length]
    chunk_t0 = extract_subsegment_at_arclength(
        segments, cumulative, 0.0, chunk_length
    )
    
    # Extract chunk t1: [chunk_length + gap, 2 * chunk_length + gap]
    chunk_t1 = extract_subsegment_at_arclength(
        segments, cumulative, chunk_length + gap, 2 * chunk_length + gap
    )
    
    return chunk_t0, chunk_t1


def sample_ray_chunks_symmetric(
    segments: List[np.ndarray],
    chunk_length: float,
    gap: float,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """
    Extract two symmetric chunks from the middle of a ray path.
    
    The chunks are centered around the path midpoint:
    - Chunk t0: from midpoint - gap/2 - chunk_length to midpoint - gap/2
    - Chunk t1: from midpoint + gap/2 to midpoint + gap/2 + chunk_length
    
    Args:
        segments: List of segments composing the full ray path
        chunk_length: Length of each chunk in pixels
        gap: Gap between the two chunks in pixels
        
    Returns:
        Tuple of (chunk_t0, chunk_t1):
        - chunk_t0: List of segments for the first chunk
        - chunk_t1: List of segments for the second chunk
    """
    if not segments:
        return [], []
    
    cumulative = compute_cumulative_arclength(segments)
    total_length = cumulative[-1]
    midpoint = total_length / 2.0
    
    # Compute interval boundaries
    t0_end = midpoint - gap / 2.0
    t0_start = t0_end - chunk_length
    t1_start = midpoint + gap / 2.0
    t1_end = t1_start + chunk_length
    
    chunk_t0 = extract_subsegment_at_arclength(segments, cumulative, t0_start, t0_end)
    chunk_t1 = extract_subsegment_at_arclength(segments, cumulative, t1_start, t1_end)
    
    return chunk_t0, chunk_t1


def get_point_at_arclength(
    segments: List[np.ndarray],
    s: float,
) -> Optional[np.ndarray]:
    """
    Get the point on the path at a given arc length.
    
    Args:
        segments: List of segments composing the path
        s: Arc length along the path
        
    Returns:
        Point at arc length s (shape (2,)), or None if s is out of range.
    """
    if not segments:
        return None
    
    cumulative = compute_cumulative_arclength(segments)
    total_length = cumulative[-1]
    
    if s < 0 or s > total_length:
        return None
    
    for i, seg in enumerate(segments):
        seg_start_s = cumulative[i]
        seg_end_s = cumulative[i + 1]
        seg_length = seg_end_s - seg_start_s
        
        if seg_length < 1e-9:
            continue
        
        if s <= seg_end_s:
            # Point is in this segment
            local_t = (s - seg_start_s) / seg_length
            point = seg[0] + local_t * (seg[1] - seg[0])
            return point
    
    # Edge case: exactly at the end
    return segments[-1][1].copy()






