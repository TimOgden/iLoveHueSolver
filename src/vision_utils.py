import sys
from typing import Self

import cv2
import networkx as nx
import numpy as np
import tqdm as tqdm
from matplotlib import pyplot as plt

from src import img_utils, geometry_utils
from src.alias_types import Color
import pathlib
from dataclasses import dataclass

from skimage import graph, color
from skimage.measure import regionprops

from src.board import Piece
from collections import Counter, defaultdict


@dataclass
class Point:
    x: int
    y: int


@dataclass
class Anchor(Point):
    radius: float
    color: Color = None

    def linear_interpolate(self, other: Self, num_points: int) -> tuple[np.array, np.array]:
        x_linear_space = np.linspace(self.x, other.x, num_points)
        y_linear_space = np.linspace(self.y, other.y, num_points)

        red_linear_space = np.linspace(self.color[0], other.color[0], num_points)
        green_linear_space = np.linspace(self.color[1], other.color[1], num_points)
        blue_linear_space = np.linspace(self.color[2], other.color[2], num_points)

        positional_linear_space = np.column_stack([x_linear_space, y_linear_space]).astype(int)
        color_linear_space = np.column_stack([red_linear_space, green_linear_space, blue_linear_space]).astype(int)
        return positional_linear_space, color_linear_space


def find_anchors(img: np.array) -> list[Anchor]:
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    ret, thresh = cv2.threshold(gray, 0, 50, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    anchors = [contour for contour in contours if 70 <= cv2.contourArea(contour) <= 85]
    points = [cv2.minEnclosingCircle(anchor) for anchor in anchors]
    points = [Anchor(int(anchor[0][0]), int(anchor[0][1]), int(anchor[1])) for anchor in points]
    return points


def approximate_contour(contour: np.array, arc_length_percent: float = .01) -> np.array:
    if arc_length_percent <= 0:
        return contour
    epsilon = arc_length_percent * cv2.arcLength(contour, True)
    approximated_contour = cv2.approxPolyDP(contour, epsilon, True)
    return approximated_contour


def _find_contour(masked_img: np.array, arc_length_percent: float = .01) -> tuple[np.array]:
    gray = cv2.cvtColor(masked_img, cv2.COLOR_RGB2GRAY)
    contours, hierarchy = cv2.findContours(gray, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    parent_hierarchies = np.reshape(hierarchy[:, :, 3] == -1, (-1,))

    valid_contours = []
    for contour, parent_hierarchy in zip(contours, parent_hierarchies):
        if parent_hierarchy:
            valid_contours.append(approximate_contour(contour, arc_length_percent))

    return tuple(valid_contours)


def find_contours(img: np.array, arc_length_percent: float = .01) -> tuple[np.array]:
    contours = []
    colors = np.unique(np.reshape(img, (-1, img.shape[2])), axis=0)
    for color in tqdm.tqdm(colors):
        if all(channel == 0 for channel in color):
            continue
        fuzziness = 5
        lower_bound_color = np.array([np.clip(channel - fuzziness, 0, 255) for channel in color])
        if all(channel == 0 for channel in lower_bound_color):
            continue
        upper_bound_color = np.array([np.clip(channel + fuzziness, 0, 255) for channel in color])
        mask = cv2.inRange(img, lower_bound_color, upper_bound_color)
        if np.count_nonzero(mask) < 256:
            continue
        contours.extend(_find_contour(cv2.bitwise_and(img, img, mask=mask), arc_length_percent=arc_length_percent))
    return contours


def sample_color(img: np.array, point: Anchor) -> Color:
    location = [point.x + int(point.radius * 1.75), point.y]
    return img[*location[::-1]]


def assign_colors_to_anchors(img: np.array, anchors: list[Anchor]) -> None:
    for anchor in anchors:
        anchor.color = sample_color(img, anchor)


def identify_pieces_graph(img: np.array) -> tuple[np.array, np.array, nx.Graph]:
    contours = find_contours(img)
    shapes = geometry_utils.match_shapes(contours)
    h, w = img.shape[:2]
    label_img = np.zeros((h, w), dtype=np.int32)
    for idx, contour in enumerate(contours, start=1):
        cv2.drawContours(label_img, [contour], -1, int(idx), thickness=-1)

    rag = graph.rag_mean_color(img, label_img, mode='distance')
    labels = graph.cut_threshold(label_img, rag, 5)

    final_rag = graph.rag_mean_color(img, labels, mode='distance')
    out_img = color.label2rgb(labels, img, kind='avg', bg_label=0)

    props = regionprops(labels)
    centroids = {}
    for p in props:
        y, x = p.centroid
        centroids[p.label] = (int(round(x)), int(round(y)))

    # --- Map each original contour (orig_label) -> final_label
    # We'll take a majority vote of `labels` within the original-contour mask.
    orig_to_final = {}
    final_label_to_orig = defaultdict(list)  # reverse: final label -> list of original contour idxs
    temp_mask = np.zeros((h, w), dtype=np.uint8)

    for orig_idx, contour in enumerate(contours, start=1):
        temp_mask[:] = 0
        cv2.drawContours(temp_mask, [contour], -1, 1, thickness=-1)  # mask of original region
        ys, xs = np.nonzero(temp_mask)
        if len(xs) == 0:
            # degenerate / empty contour; skip
            continue
        labels_in_region = labels[ys, xs]
        # choose the most common label within the original region
        most_common = Counter(labels_in_region.ravel()).most_common()
        if not most_common:
            continue
        final_label = int(most_common[0][0])  # could be 0 (background) — handle below
        if final_label == 0:
            # try to pick second most common non-zero if available
            for lab, cnt in most_common:
                if lab != 0:
                    final_label = int(lab)
                    break
            else:
                # nothing useful inside the region; skip this contour
                continue

        orig_to_final[orig_idx] = final_label
        final_label_to_orig[final_label].append(orig_idx)

    G = nx.Graph()
    for idx in final_rag.nodes:
        if idx == 0:
            continue
        mean_color = tuple(int(c) for c in np.round(final_rag.nodes[idx]['mean color']))
        center = centroids[idx]
        # decide shape: if multiple original contours mapped to this final region,
        # we keep a list of candidate shapes; you can pick one by area / score / confidence later.
        mapped_orig_idxs = final_label_to_orig.get(idx, [])
        if not mapped_orig_idxs:
            # no original contour mapped (possible if merging removed tiny regions) -> shape = None
            chosen_shape = None
        elif len(mapped_orig_idxs) == 1:
            chosen_shape = shapes[mapped_orig_idxs[0] - 1]  # shapes list idx = orig_idx-1
        else:
            # multiple original contours merged into one final region:
            # simple heuristic: pick the shape whose original contour area is largest
            best = None
            best_area = -1
            for orig_idx in mapped_orig_idxs:
                c = contours[orig_idx - 1]
                a = cv2.contourArea(c)
                if a > best_area:
                    best_area = a
                    best = shapes[orig_idx - 1]
            chosen_shape = best
        piece = Piece(center=center, color=mean_color, is_anchor=False, shape=chosen_shape)
        G.add_node(idx, piece=piece)

    n_nodes = G.number_of_nodes()
    assert len(props) == n_nodes
    return labels, out_img, G


def main():
    filename = pathlib.Path(sys.argv[1])
    img = img_utils.load_img(filename)
    labels, label_img, g = identify_pieces_graph(img)

    fig, ax = plt.subplots(ncols=2, sharex=True, sharey=True, figsize=(6, 8))
    ax[0].imshow(img)
    ax[1].imshow(label_img)

    pos = {}
    colors = []
    shape_labels = {}
    for node, data in g.nodes(data=True):
        x, y = data['piece'].center
        color = data['piece'].color
        color = (color[0]/255, color[1]/255, color[2]/255)
        shape = data['piece'].shape

        pos[node] = (x, y)
        colors.append(color)
        # shape_labels[node] = shape.shape_type
        mid = shape.line_segment_midpoint
        normal = shape.line_segment_normal

        scale = .5
        end = (mid[0] + normal[0] * scale,
               mid[1] + normal[1] * scale)
        ax[1].annotate('', xy=end, xytext=mid, arrowprops={'arrowstyle': '->', 'color': 'w'})
    nx.draw(g, pos=pos, ax=ax[1], node_color=colors, edgecolors='black', node_size=15, labels=shape_labels)
    plt.show()


if __name__ == '__main__':
    main()
