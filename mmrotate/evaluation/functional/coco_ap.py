# Copyright (c) OpenMMLab. All rights reserved.
from multiprocessing import get_context

import numpy as np
import torch
from mmcv.ops import box_iou_quadri, box_iou_rotated
from mmdet.evaluation.functional import average_precision
from mmengine.logging import print_log
from terminaltables import AsciiTable


def tpfp_default(det_bboxes,
                 gt_bboxes,
                 gt_bboxes_ignore=None,
                 iou_thr=0.5,
                 box_type='rbox',
                 area_ranges=None):
    """Check if detected bboxes are true positive or false positive.

    Args:
        det_bboxes (ndarray): Detected bboxes of this image, of shape (m, 6).
        gt_bboxes (ndarray): GT bboxes of this image, of shape (n, 5).
        gt_bboxes_ignore (ndarray): Ignored gt bboxes of this image,
            of shape (k, 5). Defaults to None
        iou_thr (float): IoU threshold to be considered as matched.
            Defaults to 0.5.
        box_type (str): Box type. If the QuadriBoxes is used, you need to
            specify 'qbox'. Defaults to 'rbox'.

    Returns:
        tuple[np.ndarray]: (tp, fp) whose elements are 0 and 1. The shape of
        each array is (num_scales, m).
    """
    # an indicator of ignored gts
    det_bboxes = np.array(det_bboxes)
    gt_ignore_inds = np.concatenate(
        (np.zeros(gt_bboxes.shape[0],
                  dtype=bool), np.ones(gt_bboxes_ignore.shape[0], dtype=bool)))
    # stack gt_bboxes and gt_bboxes_ignore for convenience
    gt_bboxes = np.vstack((gt_bboxes, gt_bboxes_ignore))

    num_dets = det_bboxes.shape[0]
    num_gts = gt_bboxes.shape[0]
    if area_ranges is None:
        area_ranges = [(None, None)]
    num_scales = len(area_ranges)
    # tp and fp are of shape (num_scales, num_gts), each row is tp or fp of
    # a certain scale
    tp = np.zeros((num_scales, num_dets), dtype=np.float32)
    fp = np.zeros((num_scales, num_dets), dtype=np.float32)

    # if there is no gt bboxes in this image, then all det bboxes
    # within area range are false positives
    if gt_bboxes.shape[0] == 0:
        if area_ranges == [(None, None)]:
            fp[...] = 1  # 无面积限制时全部标记为FP
        else:
            for k, (min_area, max_area) in enumerate(area_ranges):
                for i in range(num_dets):  # 遍历所有检测框
                    if box_type == 'rbox':
                        bbox = det_bboxes[i, :5]
                        area = bbox[2] * bbox[3]
                    elif box_type == 'qbox':
                        bbox = det_bboxes[i, :8]
                        pts = bbox.reshape(4, 2)
                        xyxy = pts[..., 0] * torch.roll(pts[..., 1], 1) - torch.roll(pts[..., 0], 1) * pts[..., 1]
                        area = 0.5 * torch.abs(torch.sum(xyxy))
                    else:
                        raise NotImplementedError
                    
                    # 检查面积是否在范围内
                    if (min_area is None or area >= min_area) and (max_area is None or area < max_area):
                        fp[k, i] = 1
        return tp, fp

    if box_type == 'rbox':
        ious = box_iou_rotated(
            torch.from_numpy(det_bboxes).float(),
            torch.from_numpy(gt_bboxes).float()).numpy()
    elif box_type == 'qbox':
        ious = box_iou_quadri(
            torch.from_numpy(det_bboxes).float(),
            torch.from_numpy(gt_bboxes).float()).numpy()
    else:
        raise NotImplementedError
    # for each det, the max iou with all gts
    ious_max = ious.max(axis=1)
    # for each det, which gt overlaps most with it
    ious_argmax = ious.argmax(axis=1)
    # sort all dets in descending order by scores
    sort_inds = np.argsort(-det_bboxes[:, -1])
    for k, (min_area, max_area) in enumerate(area_ranges):
        gt_covered = np.zeros(num_gts, dtype=bool)
        # if no area range is specified, gt_area_ignore is all False
        if min_area is None:
            gt_area_ignore = np.zeros_like(gt_ignore_inds, dtype=bool)
        else:
            gt_areas = []
            for bbox in gt_bboxes:
                if box_type == 'rbox':
                    gt_areas.append(bbox[2] * bbox[3])
                elif box_type == 'qbox':
                    pts = bbox[:8].reshape(4, 2)
                    xyxy = pts[..., 0] * torch.roll(pts[..., 1], 1) - torch.roll(pts[..., 0], 1) * pts[..., 1]
                    gt_areas.append(0.5 * torch.abs(torch.sum(xyxy)))
            gt_area_ignore = ~((np.array(gt_areas) >= min_area) & (np.array(gt_areas) < max_area))
        for i in sort_inds:
            if ious_max[i] >= iou_thr:
                matched_gt = ious_argmax[i]
                if not (gt_ignore_inds[matched_gt]
                        or gt_area_ignore[matched_gt]):
                    if not gt_covered[matched_gt]:
                        gt_covered[matched_gt] = True
                        tp[k, i] = 1
                    else:
                        fp[k, i] = 1
                # otherwise ignore this detected bbox, tp = 0, fp = 0
            elif min_area is None:
                fp[k, i] = 1
            else:
                if box_type == 'rbox':
                    bbox = det_bboxes[i, :5]
                    area = bbox[2] * bbox[3]
                elif box_type == 'qbox':
                    bbox = det_bboxes[i, :8]
                    pts = bbox.reshape(*bbox.shape[:-1], 4, 2)
                    roll_pts = torch.roll(pts, 1, dims=-2)
                    xyxy = torch.sum(
                        pts[..., 0] * roll_pts[..., 1] -
                        roll_pts[..., 0] * pts[..., 1],
                        dim=-1)
                    area = 0.5 * torch.abs(xyxy)
                else:
                    raise NotImplementedError
                if area >= min_area and area < max_area:
                    fp[k, i] = 1
    return tp, fp


def get_cls_results(det_results, annotations, class_id, box_type):
    """Get det results and gt information of a certain class.

    Args:
        det_results (list[list]): Same as `eval_map()`.
        annotations (list[dict]): Same as `eval_map()`.
        class_id (int): ID of a specific class.
        box_type (str): Box type. If the QuadriBoxes is used, you need to
            specify 'qbox'. Defaults to 'rbox'.

    Returns:
        tuple[list[np.ndarray]]: detected bboxes, gt bboxes, ignored gt bboxes
    """
    cls_dets = [img_res[class_id] for img_res in det_results]

    cls_gts = []
    cls_gts_ignore = []
    for ann in annotations:
        if len(ann['bboxes']) != 0:
            gt_inds = ann['labels'] == class_id
            cls_gts.append(ann['bboxes'][gt_inds, :])
            ignore_inds = ann['labels_ignore'] == class_id
            cls_gts_ignore.append(ann['bboxes_ignore'][ignore_inds, :])
        else:
            if box_type == 'rbox':
                cls_gts.append(torch.zeros((0, 5), dtype=torch.float64))
                cls_gts_ignore.append(torch.zeros((0, 5), dtype=torch.float64))
            elif box_type == 'qbox':
                cls_gts.append(torch.zeros((0, 8), dtype=torch.float64))
                cls_gts_ignore.append(torch.zeros((0, 8), dtype=torch.float64))
            else:
                raise NotImplementedError

    return cls_dets, cls_gts, cls_gts_ignore


def eval_rbbox_map1(det_results,
                   annotations,
                   use_07_metric=True,
                   box_type='rbox',
                   dataset=None,
                   logger=None,
                   nproc=4):
    """Evaluate mAP of a rotated dataset.

    Args:
        det_results (list[list]): [[cls1_det, cls2_det, ...], ...].
            The outer list indicates images, and the inner list indicates
            per-class detected bboxes.
        annotations (list[dict]): Ground truth annotations where each item of
            the list indicates an image. Keys of annotations are:

            - `bboxes`: numpy array of shape (n, 5)
            - `labels`: numpy array of shape (n, )
            - `bboxes_ignore` (optional): numpy array of shape (k, 5)
            - `labels_ignore` (optional): numpy array of shape (k, )
        use_07_metric (bool): Whether to use the voc07 metric.
        box_type (str): Box type. If the QuadriBoxes is used, you need to
            specify 'qbox'. Defaults to 'rbox'.
        dataset (list[str] | str, optional): Dataset name or dataset classes,
            there are minor differences in metrics for different datasets, e.g.
            "voc07", "imagenet_det", etc. Defaults to None.
        logger (logging.Logger | str, optional): The way to print the mAP
            summary. See `mmcv.utils.print_log()` for details.
            Defaults to None.
        nproc (int): Processes used for computing TP and FP.
            Defaults to 4.

    Returns:
        tuple: (mAP, [dict, dict, ...])
    """
    assert len(det_results) == len(annotations)

    num_imgs = len(det_results)
    num_classes = len(det_results[0])  # positive class num
    num_scales =  1
    
    metrics_config = [
        ('mAP50_all', 0.5, None),
        ('mAP50_tiny', 0.5, [(1**2, 20**2)]),
        ('mAP50_tiny1', 0.5, [(1**2, 8**2)]),
        ('mAP50_tiny2', 0.5, [(8**2, 12**2)]),
        ('mAP50_tiny3', 0.5, [(12**2, 20**2)]),
        ('mAP50_small', 0.5, [(20**2, 32**2)]),
        ('mAP25_all', 0.25, None)
    ]

    pool = get_context('spawn').Pool(nproc)
    metrics_dict = {name: [] for name, _, _ in metrics_config}

    for i in range(num_classes):
        # get gt and det bboxes of this class
        cls_dets, cls_gts, cls_gts_ignore = get_cls_results(
            det_results, annotations, i, box_type)
        for name, iou_thr, area_ranges in metrics_config:
            tpfp = pool.starmap(
                tpfp_default,
                zip(cls_dets, cls_gts, cls_gts_ignore,
                    [iou_thr for _ in range(num_imgs)],
                    [box_type for _ in range(num_imgs)],
                    [area_ranges for _ in range(num_imgs)]))
            tp, fp = tuple(zip(*tpfp))
            # calculate gt number of each scale
            # ignored gts or gts beyond the specific scale are not counted
            num_gts = np.zeros(num_scales, dtype=int)
            for _, bbox in enumerate(cls_gts):
                if area_ranges is None:
                    num_gts[0] += bbox.shape[0]
                else:
                    if box_type == 'rbox':
                        gt_areas = bbox[:, 2] * bbox[:, 3]
                    elif box_type == 'qbox':
                        pts = bbox.reshape(*bbox.shape[:-1], 4, 2)
                        roll_pts = torch.roll(pts, 1, dims=-2)
                        xyxy = torch.sum(
                            pts[..., 0] * roll_pts[..., 1] -
                            roll_pts[..., 0] * pts[..., 1],
                            dim=-1)
                        gt_areas = (0.5 * torch.abs(xyxy)).cpu().numpy()
                    else:
                        raise NotImplementedError
                    for k, (min_area, max_area) in enumerate(area_ranges):
                        num_gts[k] += int(((gt_areas >= min_area) & (gt_areas < max_area)).sum().item())
            # sort all det bboxes by score, also sort tp and fp
            cls_dets_stacked = np.vstack(cls_dets)
            sort_inds = np.argsort(-cls_dets_stacked[:, -1])
            tp = np.hstack(tp)[:, sort_inds]
            fp = np.hstack(fp)[:, sort_inds]
            # calculate recall and precision with tp and fp
            tp = np.cumsum(tp, axis=1)
            fp = np.cumsum(fp, axis=1)
            eps = np.finfo(np.float32).eps
            recalls = tp / np.maximum(num_gts[:, np.newaxis], eps)
            precisions = tp / np.maximum((tp + fp), eps)
            # calculate AP
            if area_ranges is None:
                recalls = recalls[0, :]
                precisions = precisions[0, :]
                num_gts = num_gts[0]
            mode = 'area' if not use_07_metric else '11points'
            ap = average_precision(recalls, precisions, mode)
            metrics_dict[name].append(ap)
    pool.close()
    mean_ap_dict = {}
    for name in metrics_dict:
        aps = [ap for ap in metrics_dict[name] if ap is not None]
        mean_ap_dict[name] = float(np.mean(aps) if aps else 0.0 )
    print_map_summary(
        mean_ap_dict, dataset, logger=logger)

    return mean_ap_dict


def print_map_summary(mean_ap_dict,
                      dataset=None,
                      logger=None):
    """Print mAP and results of each class.

    the mAP.

    Args:
        mean_ap (float): Calculated from `eval_map()`.
        dataset (list[str] | str, optional): Dataset name or dataset classes.
        logger (logging.Logger | str, optional): The way to print the mAP
            summary. See `mmcv.utils.print_log()` for details.
            Defaults to None.
    """

    if logger == 'silent':
        return

    header = list(mean_ap_dict.keys())
    values = [f'{v:.3f}' for v in mean_ap_dict.values()]

    table_data = [header, values]
    table = AsciiTable(table_data)
    table.inner_footing_row_border = True
    print_log('\n' + table.table, logger=logger)

