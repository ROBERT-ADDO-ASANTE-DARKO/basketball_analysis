def get_center_of_bbox(bbox):
    """
    Get the center coordinates of a bounding box.

    Args:
        bbox (list): A list containing the bounding box coordinates [x1, y1, x2, y2].

    Returns:
        tuple: A tuple containing the center coordinates (center_x, center_y).
    """
    x1, y1, x2, y2 = bbox
    center_x = int((x1 + x2) / 2)
    center_y = int((y1 + y2) / 2)
    return (center_x, center_y)

def get_bbox_width(bbox):
    """
    Get the width of a bounding box.

    Args:
        bbox (list): A list containing the bounding box coordinates [x1, y1, x2, y2].

    Returns:
        int: The width of the bounding box.
    """
    x1, _, x2, _ = bbox
    return int(x2 - x1)