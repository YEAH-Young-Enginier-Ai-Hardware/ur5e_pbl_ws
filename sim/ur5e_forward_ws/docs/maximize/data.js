window.feed = {
  "summary": {
    "distance_choices": 16,
    "farthest_selected": 11,
    "farther_extra_joint_deg": 135.07,
    "farther_extra_move_s": 1.89,
    "searches": 29,
    "checked": 54,
    "rejected": 4,
    "no_route": 1,
    "transfers": 29,
    "unable": 1,
    "with_fallback": 0,
    "longest_search_ms": 641.9,
    "average_search_ms": 297.45,
    "grouped_ms": 8626.0,
    "rejected_slow": 1,
    "slowest_rejected_s": 8.0,
    "grasp_limits": 0,
    "occlusion_skips": 7,
    "early_buffer_attempts": 1,
    "buffer_preflight_stops": 0,
    "buffer_returns": 0,
    "alternatives": 1,
    "budget_hits": 0,
    "mean_ms": 297.45,
    "max_ms": 641.9,
    "total_ms": 8626.0,
    "joint_plans": 31,
    "joint_max_s": 0.176,
    "joint_sum_s": 3.11,
    "held_s": 202.09,
    "held_count": 63,
    "held_max_s": 4.438,
    "camera_at_table_s": 128.58,
    "scans": 28,
    "table_max_s": 5.62,
    "scans_incl_return_s": 187.94,
    "joint_replans": 0,
    "max_carry_s": 7.686,
    "max_wrist_deg": 101.16,
    "max_excess_deg": 114.11,
    "approach_reach": {
      "auto": {
        "reached": 25,
        "tested": 25,
        "outside_steps": [],
        "min_elbow_deg": 39.57
      },
      "original": {
        "reached": 22,
        "tested": 25,
        "outside_steps": [
          21,
          22,
          23
        ],
        "min_elbow_deg": 30.04
      }
    },
    "layout_comparison": {
      "samples": 84,
      "reached": 84,
      "original": 79,
      "max_height_mm": 465
    },
    "short_approaches": 1,
    "tool_check": {
      "samples": 126695,
      "contacts": {}
    },
    "grasp_warnings": 27,
    "moved_unheld": [],
    "peak_height_mm": 376.51,
    "min_support_pct": 81.81,
    "min_edge_mm": 4.67,
    "max_error_mm": 10.6,
    "seed": 13,
    "limit": 30,
    "pallet": [
      0.19,
      0.49,
      0.3,
      0.5
    ],
    "check_tool": true,
    "on_pallet": 25,
    "valid": 25,
    "arrived": 30,
    "inspected": 27,
    "images": 63,
    "classified": 27,
    "pending": 5,
    "correct": 27,
    "layers": {
      "1": 7,
      "2": 6,
      "3": 5,
      "4": 3,
      "5": 2,
      "6": 1,
      "7": 1
    },
    "labels": {
      "H": 6,
      "N": 15,
      "F": 4
    },
    "remainder": {
      "supply": 5
    },
    "seconds": 1263,
    "errors": [],
    "motion": {
      "samples": 126695,
      "images": 63,
      "max_forward_deg": 2.49,
      "min_j4_deg": -230.116,
      "min_j6_deg": -180.0,
      "off_branch": 0,
      "supply": {
        "count": 29,
        "lateral_mm": 4.079,
        "tilt_deg": 0.2
      },
      "pallet": {
        "count": 25,
        "lateral_mm": 0.995,
        "tilt_deg": 0.311
      },
      "buffer": {
        "count": 6,
        "lateral_mm": 0.99,
        "tilt_deg": 0.201
      }
    },
    "settle": {
      "seconds": 10.0,
      "drift_mm": 2.1426,
      "tilt_deg": 1.6677
    },
    "offsets": {
      "distance_mm": 3,
      "worst": {
        "name": "C4_4",
        "on": "B4_2",
        "observed_pct": 81.81,
        "x_minus": 82.44,
        "x_plus": 79.98,
        "y_minus": 82.3,
        "y_plus": 80.14,
        "lowest_pct": 79.98,
        "direction": "x_plus"
      },
      "below_80": [
        "C4_4"
      ]
    }
  },
  "rows": [
    {
      "name": "C3",
      "expected": "H",
      "read": "H",
      "face": "top",
      "views": 1,
      "route": "direct",
      "layer": 1,
      "on": "deck",
      "support_pct": 100.0,
      "edge_mm": 5.88,
      "tilt_deg": 0.079,
      "error_mm": 10.6,
      "x_mm": 290.45,
      "y_mm": 341.93,
      "z_mm": 79.71,
      "issues": "",
      "frames": [
        [
          "0°",
          "frames/C3-1.png",
          "파지 전 윗면에서 H 라벨 확인"
        ]
      ],
      "best": 0
    },
    {
      "name": "H1_2",
      "expected": "H",
      "read": "H",
      "face": "top",
      "views": 1,
      "route": "direct",
      "layer": 1,
      "on": "deck",
      "support_pct": 100.0,
      "edge_mm": 7.67,
      "tilt_deg": 0.219,
      "error_mm": 2.29,
      "x_mm": 452.25,
      "y_mm": 336.26,
      "z_mm": 59.69,
      "issues": "",
      "frames": [
        [
          "0°",
          "frames/H1_2-1.png",
          "파지 전 윗면에서 H 라벨 확인"
        ]
      ],
      "best": 0
    },
    {
      "name": "C4",
      "expected": "H",
      "read": "H",
      "face": "top",
      "views": 1,
      "route": "direct",
      "layer": 1,
      "on": "deck",
      "support_pct": 100.0,
      "edge_mm": 4.89,
      "tilt_deg": 0.098,
      "error_mm": 2.34,
      "x_mm": 442.27,
      "y_mm": 455.09,
      "z_mm": 46.97,
      "issues": "",
      "frames": [
        [
          "0°",
          "frames/C4-1.png",
          "파지 전 윗면에서 H 라벨 확인"
        ]
      ],
      "best": 0
    },
    {
      "name": "H1",
      "expected": "N",
      "read": "N",
      "face": "-",
      "views": 1,
      "route": "direct",
      "layer": 2,
      "on": "H1_2",
      "support_pct": 96.41,
      "edge_mm": 5.88,
      "tilt_deg": 0.426,
      "error_mm": 3.96,
      "x_mm": 453.89,
      "y_mm": 335.72,
      "z_mm": 129.31,
      "issues": "",
      "frames": [
        [
          "0°",
          "frames/H1-1.png",
          "이 방향에서 라벨이 보이지 않음"
        ]
      ],
      "best": 0
    },
    {
      "name": "B1_2",
      "expected": "H",
      "read": "H",
      "face": "side",
      "views": 3,
      "route": "direct",
      "layer": 1,
      "on": "deck",
      "support_pct": 100.0,
      "edge_mm": 9.28,
      "tilt_deg": 0.078,
      "error_mm": 4.5,
      "x_mm": 344.36,
      "y_mm": 468.05,
      "z_mm": 44.64,
      "issues": "",
      "frames": [
        [
          "0°",
          "frames/B1_2-1.png",
          "이 방향에서 라벨이 보이지 않음"
        ],
        [
          "−90°",
          "frames/B1_2-2.png",
          "이 방향에서 라벨이 보이지 않음"
        ],
        [
          "−180°",
          "frames/B1_2-3.png",
          "정면에서 H 라벨 확인"
        ]
      ],
      "best": 2
    },
    {
      "name": "B4",
      "expected": "N",
      "read": "N",
      "face": "-",
      "views": 4,
      "route": "direct",
      "layer": 1,
      "on": "deck",
      "support_pct": 100.0,
      "edge_mm": 4.67,
      "tilt_deg": 0.017,
      "error_mm": 2.45,
      "x_mm": 380.44,
      "y_mm": 338.06,
      "z_mm": 59.79,
      "issues": "",
      "frames": [
        [
          "0°",
          "frames/B4-1.png",
          "이 방향에서 라벨이 보이지 않음"
        ],
        [
          "−90°",
          "frames/B4-2.png",
          "이 방향에서 라벨이 보이지 않음"
        ],
        [
          "−180°",
          "frames/B4-3.png",
          "이 방향에서 라벨이 보이지 않음"
        ],
        [
          "+90°",
          "frames/B4-4.png",
          "이 방향에서 라벨이 보이지 않음"
        ]
      ],
      "best": 0
    },
    {
      "name": "C4_2",
      "expected": "N",
      "read": "N",
      "face": "-",
      "views": 1,
      "route": "direct",
      "layer": 2,
      "on": "C4",
      "support_pct": 99.74,
      "edge_mm": 5.05,
      "tilt_deg": 0.176,
      "error_mm": 2.76,
      "x_mm": 442.47,
      "y_mm": 454.91,
      "z_mm": 91.27,
      "issues": "",
      "frames": [
        [
          "0°",
          "frames/C4_2-1.png",
          "이 방향에서 라벨이 보이지 않음"
        ]
      ],
      "best": 0
    },
    {
      "name": "H3",
      "expected": "N",
      "read": "N",
      "face": "-",
      "views": 4,
      "route": "direct",
      "layer": 3,
      "on": "C4_2",
      "support_pct": 99.95,
      "edge_mm": 6.7,
      "tilt_deg": 0.351,
      "error_mm": 4.04,
      "x_mm": 443.38,
      "y_mm": 453.86,
      "z_mm": 158.1,
      "issues": "",
      "frames": [
        [
          "0°",
          "frames/H3-1.png",
          "이 방향에서 라벨이 보이지 않음"
        ],
        [
          "−90°",
          "frames/H3-2.png",
          "이 방향에서 라벨이 보이지 않음"
        ],
        [
          "−180°",
          "frames/H3-3.png",
          "이 방향에서 라벨이 보이지 않음"
        ],
        [
          "+90°",
          "frames/H3-4.png",
          "이 방향에서 라벨이 보이지 않음"
        ]
      ],
      "best": 0
    },
    {
      "name": "C1_2",
      "expected": "N",
      "read": "N",
      "face": "-",
      "views": 1,
      "route": "direct",
      "layer": 3,
      "on": "H1",
      "support_pct": 96.45,
      "edge_mm": 6.58,
      "tilt_deg": 0.388,
      "error_mm": 3.37,
      "x_mm": 458.23,
      "y_mm": 334.86,
      "z_mm": 204.07,
      "issues": "",
      "frames": [
        [
          "0°",
          "frames/C1_2-1.png",
          "이 방향에서 라벨이 보이지 않음"
        ]
      ],
      "best": 0
    },
    {
      "name": "C2",
      "expected": "F",
      "read": "F",
      "face": "bottom",
      "views": 1,
      "route": "F buffer",
      "layer": 5,
      "on": "B6_2",
      "support_pct": 91.93,
      "edge_mm": 17.56,
      "tilt_deg": 1.623,
      "error_mm": 8.31,
      "x_mm": 259.68,
      "y_mm": 449.93,
      "z_mm": 322.6,
      "issues": "",
      "frames": [
        [
          "0°",
          "frames/C2-1.png",
          "정면에서 F 라벨 확인"
        ]
      ],
      "best": 0
    },
    {
      "name": "B2_2",
      "expected": "N",
      "read": "N",
      "face": "-",
      "views": 4,
      "route": "direct",
      "layer": 2,
      "on": "B1_2",
      "support_pct": 86.59,
      "edge_mm": 12.52,
      "tilt_deg": 0.259,
      "error_mm": 3.79,
      "x_mm": 348.7,
      "y_mm": 466.09,
      "z_mm": 86.69,
      "issues": "",
      "frames": [
        [
          "0°",
          "frames/B2_2-1.png",
          "이 방향에서 라벨이 보이지 않음"
        ],
        [
          "−90°",
          "frames/B2_2-2.png",
          "이 방향에서 라벨이 보이지 않음"
        ],
        [
          "−180°",
          "frames/B2_2-3.png",
          "이 방향에서 라벨이 보이지 않음"
        ],
        [
          "+90°",
          "frames/B2_2-4.png",
          "이 방향에서 라벨이 보이지 않음"
        ]
      ],
      "best": 0
    },
    {
      "name": "B6",
      "expected": "F",
      "read": "F",
      "face": "side",
      "views": 2,
      "route": "direct",
      "layer": 2,
      "on": "B4",
      "support_pct": 99.99,
      "edge_mm": 10.57,
      "tilt_deg": 0.053,
      "error_mm": 2.62,
      "x_mm": 382.39,
      "y_mm": 341.0,
      "z_mm": 149.62,
      "issues": "",
      "frames": [
        [
          "0°",
          "frames/B6-1.png",
          "이 방향에서 라벨이 보이지 않음"
        ],
        [
          "−90°",
          "frames/B6-2.png",
          "정면에서 F 라벨 확인"
        ]
      ],
      "best": 1
    },
    {
      "name": "B3",
      "expected": "N",
      "read": "N",
      "face": "-",
      "views": 4,
      "route": "direct",
      "layer": 4,
      "on": "H3",
      "support_pct": 86.13,
      "edge_mm": 9.46,
      "tilt_deg": 0.404,
      "error_mm": 4.16,
      "x_mm": 444.35,
      "y_mm": 454.0,
      "z_mm": 230.04,
      "issues": "",
      "frames": [
        [
          "0°",
          "frames/B3-1.png",
          "이 방향에서 라벨이 보이지 않음"
        ],
        [
          "−90°",
          "frames/B3-2.png",
          "이 방향에서 라벨이 보이지 않음"
        ],
        [
          "−180°",
          "frames/B3-3.png",
          "이 방향에서 라벨이 보이지 않음"
        ],
        [
          "+90°",
          "frames/B3-4.png",
          "이 방향에서 라벨이 보이지 않음"
        ]
      ],
      "best": 0
    },
    {
      "name": "H2",
      "expected": "N",
      "read": "N",
      "face": "-",
      "views": 4,
      "route": "direct",
      "layer": 2,
      "on": "C3",
      "support_pct": 98.9,
      "edge_mm": 8.48,
      "tilt_deg": 0.136,
      "error_mm": 3.1,
      "x_mm": 293.97,
      "y_mm": 340.42,
      "z_mm": 159.33,
      "issues": "",
      "frames": [
        [
          "0°",
          "frames/H2-1.png",
          "이 방향에서 라벨이 보이지 않음"
        ],
        [
          "−90°",
          "frames/H2-2.png",
          "이 방향에서 라벨이 보이지 않음"
        ],
        [
          "−180°",
          "frames/H2-3.png",
          "이 방향에서 라벨이 보이지 않음"
        ],
        [
          "+90°",
          "frames/H2-4.png",
          "이 방향에서 라벨이 보이지 않음"
        ]
      ],
      "best": 0
    },
    {
      "name": "B2",
      "expected": "F",
      "read": "F",
      "face": "side",
      "views": 1,
      "route": "F buffer",
      "layer": 4,
      "on": "B1",
      "support_pct": 87.16,
      "edge_mm": 12.21,
      "tilt_deg": 0.467,
      "error_mm": 5.97,
      "x_mm": 355.82,
      "y_mm": 466.17,
      "z_mm": 171.18,
      "issues": "",
      "frames": [
        [
          "0°",
          "frames/B2-1.png",
          "파지 전 F 라벨 확인"
        ]
      ],
      "best": 0
    },
    {
      "name": "B1",
      "expected": "N",
      "read": "N",
      "face": "-",
      "views": 4,
      "route": "direct",
      "layer": 3,
      "on": "B2_2",
      "support_pct": 93.31,
      "edge_mm": 9.91,
      "tilt_deg": 0.337,
      "error_mm": 1.46,
      "x_mm": 350.77,
      "y_mm": 467.49,
      "z_mm": 128.86,
      "issues": "",
      "frames": [
        [
          "0°",
          "frames/B1-1.png",
          "이 방향에서 라벨이 보이지 않음"
        ],
        [
          "−90°",
          "frames/B1-2.png",
          "이 방향에서 라벨이 보이지 않음"
        ],
        [
          "−180°",
          "frames/B1-3.png",
          "이 방향에서 라벨이 보이지 않음"
        ],
        [
          "+90°",
          "frames/B1-4.png",
          "이 방향에서 라벨이 보이지 않음"
        ]
      ],
      "best": 0
    },
    {
      "name": "C4_3",
      "expected": "H",
      "read": "H",
      "face": "top",
      "views": 1,
      "route": "direct",
      "layer": 1,
      "on": "deck",
      "support_pct": 100.0,
      "edge_mm": 5.19,
      "tilt_deg": 0.121,
      "error_mm": 3.7,
      "x_mm": 243.67,
      "y_mm": 454.79,
      "z_mm": 47.08,
      "issues": "",
      "frames": [
        [
          "0°",
          "frames/C4_3-1.png",
          "파지 전 윗면에서 H 라벨 확인"
        ]
      ],
      "best": 0
    },
    {
      "name": "C1_3",
      "expected": "H",
      "read": "H",
      "face": "top",
      "views": 1,
      "route": "direct",
      "layer": 1,
      "on": "deck",
      "support_pct": 100.0,
      "edge_mm": 11.25,
      "tilt_deg": 0.023,
      "error_mm": 2.31,
      "x_mm": 226.93,
      "y_mm": 336.26,
      "z_mm": 64.89,
      "issues": "",
      "frames": [
        [
          "0°",
          "frames/C1_3-1.png",
          "파지 전 윗면에서 H 라벨 확인"
        ]
      ],
      "best": 0
    },
    {
      "name": "B4_2",
      "expected": "N",
      "read": "N",
      "face": "-",
      "views": 4,
      "route": "direct",
      "layer": 2,
      "on": "C4_3",
      "support_pct": 95.14,
      "edge_mm": 13.73,
      "tilt_deg": 0.335,
      "error_mm": 2.76,
      "x_mm": 245.52,
      "y_mm": 452.5,
      "z_mm": 104.01,
      "issues": "",
      "frames": [
        [
          "0°",
          "frames/B4_2-1.png",
          "이 방향에서 라벨이 보이지 않음"
        ],
        [
          "−90°",
          "frames/B4_2-2.png",
          "이 방향에서 라벨이 보이지 않음"
        ],
        [
          "−180°",
          "frames/B4_2-3.png",
          "이 방향에서 라벨이 보이지 않음"
        ],
        [
          "+90°",
          "frames/B4_2-4.png",
          "이 방향에서 라벨이 보이지 않음"
        ]
      ],
      "best": 0
    },
    {
      "name": "C4_4",
      "expected": "N",
      "read": "N",
      "face": "-",
      "views": 1,
      "route": "direct",
      "layer": 3,
      "on": "B4_2",
      "support_pct": 81.81,
      "edge_mm": 4.71,
      "tilt_deg": 1.12,
      "error_mm": 4.62,
      "x_mm": 249.36,
      "y_mm": 455.09,
      "z_mm": 160.97,
      "issues": "",
      "frames": [
        [
          "0°",
          "frames/C4_4-1.png",
          "이 방향에서 라벨이 보이지 않음"
        ]
      ],
      "best": 0
    },
    {
      "name": "H1_3",
      "code": "H1",
      "expected": "H",
      "read": "H",
      "views": 1,
      "location": "supply",
      "reason": "no_deck",
      "frames": [
        [
          "0°",
          "frames/H1_3-1.png",
          "정면에서 H 라벨 확인"
        ]
      ],
      "face": "bottom",
      "best": 0
    },
    {
      "name": "B6_2",
      "expected": "N",
      "read": "N",
      "face": "-",
      "views": 4,
      "route": "direct",
      "layer": 4,
      "on": "C4_4",
      "support_pct": 98.97,
      "edge_mm": 14.97,
      "tilt_deg": 1.659,
      "error_mm": 4.13,
      "x_mm": 253.38,
      "y_mm": 453.74,
      "z_mm": 237.99,
      "issues": "",
      "frames": [
        [
          "0°",
          "frames/B6_2-1.png",
          "이 방향에서 라벨이 보이지 않음"
        ],
        [
          "−90°",
          "frames/B6_2-2.png",
          "이 방향에서 라벨이 보이지 않음"
        ],
        [
          "−180°",
          "frames/B6_2-3.png",
          "이 방향에서 라벨이 보이지 않음"
        ],
        [
          "+90°",
          "frames/B6_2-4.png",
          "이 방향에서 라벨이 보이지 않음"
        ]
      ],
      "best": 0
    },
    {
      "name": "B3_2",
      "expected": "N",
      "read": "N",
      "face": "-",
      "views": 4,
      "route": "direct",
      "layer": 5,
      "on": "B3",
      "support_pct": 93.67,
      "edge_mm": 4.96,
      "tilt_deg": 0.417,
      "error_mm": 4.05,
      "x_mm": 448.68,
      "y_mm": 453.32,
      "z_mm": 284.54,
      "issues": "",
      "frames": [
        [
          "0°",
          "frames/B3_2-1.png",
          "이 방향에서 라벨이 보이지 않음"
        ],
        [
          "−90°",
          "frames/B3_2-2.png",
          "이 방향에서 라벨이 보이지 않음"
        ],
        [
          "−180°",
          "frames/B3_2-3.png",
          "이 방향에서 라벨이 보이지 않음"
        ],
        [
          "+90°",
          "frames/B3_2-4.png",
          "이 방향에서 라벨이 보이지 않음"
        ]
      ],
      "best": 0
    },
    {
      "name": "B5",
      "expected": "N",
      "read": "N",
      "face": "-",
      "views": 4,
      "route": "direct",
      "layer": 6,
      "on": "B3_2",
      "support_pct": 92.48,
      "edge_mm": 6.67,
      "tilt_deg": 0.297,
      "error_mm": 3.94,
      "x_mm": 445.13,
      "y_mm": 452.46,
      "z_mm": 334.22,
      "issues": "",
      "frames": [
        [
          "0°",
          "frames/B5-1.png",
          "이 방향에서 라벨이 보이지 않음"
        ],
        [
          "−90°",
          "frames/B5-2.png",
          "이 방향에서 라벨이 보이지 않음"
        ],
        [
          "−180°",
          "frames/B5-3.png",
          "이 방향에서 라벨이 보이지 않음"
        ],
        [
          "+90°",
          "frames/B5-4.png",
          "이 방향에서 라벨이 보이지 않음"
        ]
      ],
      "best": 0
    },
    {
      "name": "B5_3",
      "expected": "N",
      "read": "N",
      "face": "-",
      "views": 4,
      "route": "direct",
      "layer": 7,
      "on": "B5",
      "support_pct": 96.32,
      "edge_mm": 4.88,
      "tilt_deg": 0.297,
      "error_mm": 5.33,
      "x_mm": 447.04,
      "y_mm": 452.99,
      "z_mm": 379.01,
      "issues": "",
      "frames": [
        [
          "0°",
          "frames/B5_3-1.png",
          "이 방향에서 라벨이 보이지 않음"
        ],
        [
          "−90°",
          "frames/B5_3-2.png",
          "이 방향에서 라벨이 보이지 않음"
        ],
        [
          "−180°",
          "frames/B5_3-3.png",
          "이 방향에서 라벨이 보이지 않음"
        ],
        [
          "+90°",
          "frames/B5_3-4.png",
          "이 방향에서 라벨이 보이지 않음"
        ]
      ],
      "best": 0
    },
    {
      "name": "C1",
      "expected": "F",
      "read": "F",
      "face": "top",
      "views": 1,
      "route": "F buffer",
      "layer": 3,
      "on": "H2",
      "support_pct": 100,
      "edge_mm": 14.55,
      "tilt_deg": 0.136,
      "error_mm": 2.83,
      "x_mm": 297.66,
      "y_mm": 339.59,
      "z_mm": 224.11,
      "issues": "",
      "frames": [
        [
          "0°",
          "frames/C1-1.png",
          "파지 전 윗면에서 F 라벨 확인"
        ]
      ],
      "best": 0
    },
    {
      "name": "B5_2",
      "code": "B5",
      "expected": "F",
      "read": "F",
      "views": 1,
      "location": "supply",
      "reason": "no_short_path",
      "frames": [
        [
          "0°",
          "frames/B5_2-1.png",
          "정면에서 F 라벨 확인"
        ]
      ],
      "face": "side",
      "best": 0
    },
    {
      "name": "C3_2",
      "code": "C3",
      "expected": "H",
      "read": "-",
      "views": 0,
      "location": "supply",
      "reason": "no_deck",
      "frames": [],
      "face": "top",
      "best": 0
    },
    {
      "name": "B3_3",
      "code": "B3",
      "expected": "H",
      "read": "-",
      "views": 0,
      "location": "supply",
      "reason": "no_deck",
      "frames": [],
      "face": "top",
      "best": 0
    },
    {
      "name": "C4_5",
      "code": "C4",
      "expected": "F",
      "read": "-",
      "views": 0,
      "location": "supply",
      "reason": "no_compatible_spot",
      "frames": [],
      "face": "bottom",
      "best": 0
    }
  ],
  "moves": [
    {
      "policy": "recorded",
      "step": 1,
      "name": "C3",
      "layer": 1,
      "radius_mm": 454.8,
      "obstruction": "",
      "planning_ms": 253.7,
      "carry_s": 6.18,
      "wrist_deg": 36.82,
      "candidates": [
        {
          "rank": 0,
          "xy": [
            0.301,
            0.341
          ],
          "layer": 1,
          "yaw": 90,
          "carry": 6.18,
          "lower": 1.23,
          "height": 0.2163,
          "descent_mm": 112.0,
          "travel": 335.33,
          "excess": 64.73,
          "wrist": 36.82,
          "score": 8.73,
          "ms": 124.6,
          "selected": true
        },
        {
          "rank": 1,
          "xy": [
            0.441,
            0.456
          ],
          "layer": 1,
          "yaw": 90,
          "carry": 6.221,
          "lower": 1.134,
          "height": 0.2163,
          "descent_mm": 112.0,
          "travel": 345.91,
          "excess": 76.91,
          "wrist": 37.44,
          "score": 12.274,
          "ms": 128.7,
          "selected": false
        }
      ],
      "points": [
        [
          308.9,
          372.8
        ],
        [
          302.5,
          375.8
        ],
        [
          295.7,
          377.5
        ],
        [
          288.6,
          377.8
        ],
        [
          281.7,
          376.8
        ],
        [
          275.0,
          374.4
        ],
        [
          269.0,
          370.7
        ],
        [
          263.8,
          366.0
        ],
        [
          259.6,
          360.3
        ],
        [
          256.6,
          353.9
        ],
        [
          254.9,
          347.1
        ],
        [
          254.5,
          340.0
        ],
        [
          255.6,
          333.0
        ],
        [
          258.0,
          326.4
        ],
        [
          261.6,
          320.4
        ],
        [
          266.4,
          315.1
        ],
        [
          272.1,
          310.9
        ],
        [
          278.5,
          307.9
        ],
        [
          285.3,
          306.3
        ],
        [
          292.4,
          305.9
        ],
        [
          299.3,
          307.0
        ],
        [
          306.0,
          309.4
        ],
        [
          312.0,
          313.0
        ],
        [
          317.2,
          317.8
        ],
        [
          321.4,
          323.5
        ],
        [
          324.4,
          329.8
        ],
        [
          326.1,
          336.7
        ],
        [
          326.4,
          343.7
        ],
        [
          325.4,
          350.7
        ],
        [
          323.0,
          357.4
        ],
        [
          319.4,
          363.4
        ],
        [
          314.6,
          368.6
        ]
      ],
      "side": "−Y",
      "after_s": 9.9,
      "release": "steps/01-release.png",
      "after": "steps/01-after.png"
    },
    {
      "policy": "recorded",
      "step": 2,
      "name": "H1_2",
      "layer": 1,
      "radius_mm": 561.6,
      "obstruction": "",
      "planning_ms": 325.2,
      "carry_s": 5.843,
      "wrist_deg": 27.91,
      "candidates": [
        {
          "rank": 0,
          "xy": [
            0.45,
            0.336
          ],
          "layer": 1,
          "yaw": 90,
          "carry": 5.843,
          "lower": 1.171,
          "height": 0.1811,
          "descent_mm": 112.0,
          "travel": 291.96,
          "excess": 63.56,
          "wrist": 27.91,
          "score": 8.157,
          "ms": 108.0,
          "selected": true
        },
        {
          "rank": 1,
          "xy": [
            0.225,
            0.336
          ],
          "layer": 1,
          "yaw": 90,
          "reject": "preview lower: straight path only 21% feasible",
          "ms": 216.8,
          "selected": false
        }
      ],
      "points": [
        [
          438.8,
          363.0
        ],
        [
          422.4,
          337.8
        ],
        [
          435.9,
          311.0
        ],
        [
          465.9,
          309.4
        ],
        [
          482.3,
          334.5
        ],
        [
          468.8,
          361.3
        ]
      ],
      "side": "−Y",
      "after_s": 9.83,
      "release": "steps/02-release.png",
      "after": "steps/02-after.png"
    },
    {
      "policy": "recorded",
      "step": 3,
      "name": "C4",
      "layer": 1,
      "radius_mm": 632.9,
      "obstruction": "",
      "planning_ms": 291.8,
      "carry_s": 5.714,
      "wrist_deg": 37.21,
      "candidates": [
        {
          "rank": 0,
          "xy": [
            0.44,
            0.455
          ],
          "layer": 1,
          "yaw": 90,
          "carry": 5.714,
          "lower": 1.12,
          "height": 0.1482,
          "descent_mm": 112.0,
          "travel": 322.58,
          "excess": 81.41,
          "wrist": 37.21,
          "score": 8.319,
          "ms": 145.7,
          "selected": true
        },
        {
          "rank": 1,
          "xy": [
            0.24,
            0.455
          ],
          "layer": 1,
          "yaw": 90,
          "carry": 5.923,
          "lower": 1.406,
          "height": 0.1732,
          "descent_mm": 137.0,
          "travel": 374.23,
          "excess": 87.54,
          "wrist": 50.78,
          "score": 8.976,
          "ms": 145.8,
          "selected": false
        }
      ],
      "points": [
        [
          402.4,
          458.5
        ],
        [
          402.5,
          450.6
        ],
        [
          404.2,
          443.0
        ],
        [
          407.3,
          435.8
        ],
        [
          411.7,
          429.3
        ],
        [
          417.3,
          423.8
        ],
        [
          423.9,
          419.5
        ],
        [
          431.2,
          416.6
        ],
        [
          438.9,
          415.2
        ],
        [
          446.7,
          415.3
        ],
        [
          454.4,
          416.9
        ],
        [
          461.6,
          420.0
        ],
        [
          468.1,
          424.5
        ],
        [
          473.5,
          430.1
        ],
        [
          477.8,
          436.6
        ],
        [
          480.7,
          443.9
        ],
        [
          482.2,
          451.6
        ],
        [
          482.1,
          459.5
        ],
        [
          480.4,
          467.2
        ],
        [
          477.3,
          474.4
        ],
        [
          472.9,
          480.8
        ],
        [
          467.3,
          486.3
        ],
        [
          460.7,
          490.6
        ],
        [
          453.4,
          493.5
        ],
        [
          445.7,
          494.9
        ],
        [
          437.9,
          494.8
        ],
        [
          430.2,
          493.2
        ],
        [
          423.0,
          490.1
        ],
        [
          416.5,
          485.7
        ],
        [
          411.1,
          480.0
        ],
        [
          406.8,
          473.5
        ],
        [
          403.9,
          466.2
        ]
      ],
      "side": "+Y",
      "after_s": 9.67,
      "release": "steps/03-release.png",
      "after": "steps/03-after.png"
    },
    {
      "policy": "recorded",
      "step": 4,
      "name": "H1",
      "layer": 2,
      "radius_mm": 561.6,
      "obstruction": "",
      "planning_ms": 306.8,
      "carry_s": 6.192,
      "wrist_deg": 27.91,
      "candidates": [
        {
          "rank": 0,
          "xy": [
            0.45,
            0.336
          ],
          "layer": 2,
          "yaw": 90,
          "carry": 6.192,
          "lower": 1.079,
          "height": 0.2386,
          "descent_mm": 100.0,
          "travel": 306.35,
          "excess": 61.41,
          "wrist": 27.91,
          "score": 9.19,
          "ms": 95.7,
          "selected": true
        },
        {
          "rank": 1,
          "xy": [
            0.225,
            0.336
          ],
          "layer": 1,
          "yaw": 90,
          "reject": "preview lower: straight path only 21% feasible",
          "ms": 210.8,
          "selected": false
        }
      ],
      "points": [
        [
          438.6,
          361.3
        ],
        [
          424.1,
          335.0
        ],
        [
          439.6,
          309.3
        ],
        [
          469.6,
          309.8
        ],
        [
          484.1,
          336.1
        ],
        [
          468.6,
          361.8
        ]
      ],
      "side": "−Y",
      "after_s": 9.26,
      "release": "steps/04-release.png",
      "after": "steps/04-after.png"
    },
    {
      "policy": "recorded",
      "step": 5,
      "name": "B1_2",
      "layer": 1,
      "radius_mm": 578.1,
      "obstruction": "",
      "planning_ms": 301.0,
      "carry_s": 6.36,
      "wrist_deg": 101.16,
      "candidates": [
        {
          "rank": 0,
          "xy": [
            0.34,
            0.4675
          ],
          "layer": 1,
          "yaw": 90,
          "carry": 6.36,
          "lower": 1.553,
          "height": 0.2079,
          "descent_mm": 167.0,
          "travel": 429.45,
          "excess": 99.76,
          "wrist": 101.16,
          "score": 9.733,
          "ms": 152.1,
          "selected": true
        },
        {
          "rank": 1,
          "xy": [
            0.24,
            0.4525
          ],
          "layer": 1,
          "yaw": 90,
          "carry": 6.568,
          "lower": 1.631,
          "height": 0.2079,
          "descent_mm": 167.0,
          "travel": 449.72,
          "excess": 100.85,
          "wrist": 107.48,
          "score": 13.496,
          "ms": 148.6,
          "selected": false
        }
      ],
      "points": [
        [
          309.5,
          445.4
        ],
        [
          379.5,
          445.7
        ],
        [
          379.3,
          490.7
        ],
        [
          309.3,
          490.4
        ]
      ],
      "side": "+Y",
      "after_s": 10.33,
      "release": "steps/05-release.png",
      "after": "steps/05-after.png"
    },
    {
      "policy": "recorded",
      "step": 6,
      "name": "B4",
      "layer": 1,
      "radius_mm": 507.1,
      "obstruction": "",
      "planning_ms": 313.2,
      "carry_s": 6.161,
      "wrist_deg": 40.3,
      "candidates": [
        {
          "rank": 0,
          "xy": [
            0.378,
            0.338
          ],
          "layer": 1,
          "yaw": 90,
          "carry": 6.161,
          "lower": 1.624,
          "height": 0.2328,
          "descent_mm": 167.0,
          "travel": 334.53,
          "excess": 78.12,
          "wrist": 40.3,
          "score": 8.987,
          "ms": 131.0,
          "selected": true
        },
        {
          "rank": 1,
          "xy": [
            0.238,
            0.453
          ],
          "layer": 1,
          "yaw": 90,
          "carry": 6.315,
          "lower": 1.619,
          "height": 0.2328,
          "descent_mm": 167.0,
          "travel": 379.55,
          "excess": 123.23,
          "wrist": 40.11,
          "score": 13.19,
          "ms": 181.9,
          "selected": false
        }
      ],
      "points": [
        [
          347.8,
          371.5
        ],
        [
          347.1,
          305.5
        ],
        [
          413.1,
          304.7
        ],
        [
          413.8,
          370.7
        ]
      ],
      "side": "−Y",
      "after_s": 10.16,
      "release": "steps/06-release.png",
      "after": "steps/06-after.png"
    },
    {
      "policy": "recorded",
      "step": 7,
      "name": "C4_2",
      "layer": 2,
      "radius_mm": 632.9,
      "obstruction": "",
      "planning_ms": 259.9,
      "carry_s": 6.034,
      "wrist_deg": 37.21,
      "candidates": [
        {
          "rank": 0,
          "xy": [
            0.44,
            0.455
          ],
          "layer": 2,
          "yaw": 90,
          "carry": 6.034,
          "lower": 1.199,
          "height": 0.2039,
          "descent_mm": 122.0,
          "travel": 336.14,
          "excess": 79.39,
          "wrist": 37.21,
          "score": 9.158,
          "ms": 109.4,
          "selected": true
        },
        {
          "rank": 1,
          "xy": [
            0.24,
            0.455
          ],
          "layer": 1,
          "yaw": 90,
          "carry": 6.093,
          "lower": 1.63,
          "height": 0.2039,
          "descent_mm": 167.0,
          "travel": 381.46,
          "excess": 92.5,
          "wrist": 50.78,
          "score": 12.924,
          "ms": 150.3,
          "selected": false
        }
      ],
      "points": [
        [
          481.4,
          445.6
        ],
        [
          482.5,
          453.3
        ],
        [
          482.0,
          461.2
        ],
        [
          480.0,
          468.7
        ],
        [
          476.6,
          475.8
        ],
        [
          471.9,
          482.0
        ],
        [
          466.0,
          487.2
        ],
        [
          459.2,
          491.2
        ],
        [
          451.8,
          493.8
        ],
        [
          444.1,
          494.8
        ],
        [
          436.2,
          494.4
        ],
        [
          428.6,
          492.4
        ],
        [
          421.6,
          488.9
        ],
        [
          415.3,
          484.2
        ],
        [
          410.1,
          478.3
        ],
        [
          406.2,
          471.6
        ],
        [
          403.6,
          464.2
        ],
        [
          402.6,
          456.4
        ],
        [
          403.0,
          448.6
        ],
        [
          405.0,
          441.0
        ],
        [
          408.4,
          433.9
        ],
        [
          413.2,
          427.7
        ],
        [
          419.0,
          422.5
        ],
        [
          425.8,
          418.5
        ],
        [
          433.2,
          416.0
        ],
        [
          441.0,
          414.9
        ],
        [
          448.8,
          415.4
        ],
        [
          456.4,
          417.3
        ],
        [
          463.5,
          420.8
        ],
        [
          469.7,
          425.5
        ],
        [
          474.9,
          431.4
        ],
        [
          478.9,
          438.1
        ]
      ],
      "side": "+Y",
      "after_s": 9.65,
      "release": "steps/07-release.png",
      "after": "steps/07-after.png"
    },
    {
      "policy": "recorded",
      "step": 8,
      "name": "H3",
      "layer": 3,
      "radius_mm": 632.5,
      "obstruction": "",
      "planning_ms": 287.7,
      "carry_s": 6.529,
      "wrist_deg": 31.2,
      "candidates": [
        {
          "rank": 0,
          "xy": [
            0.4398,
            0.4545
          ],
          "layer": 3,
          "yaw": 90,
          "carry": 6.529,
          "lower": 1.067,
          "height": 0.2748,
          "descent_mm": 100.0,
          "travel": 349.09,
          "excess": 72.61,
          "wrist": 31.2,
          "score": 10.024,
          "ms": 125.6,
          "selected": true
        },
        {
          "rank": 1,
          "xy": [
            0.2398,
            0.4545
          ],
          "layer": 1,
          "yaw": 90,
          "carry": 6.431,
          "lower": 1.607,
          "height": 0.2518,
          "descent_mm": 167.0,
          "travel": 384.49,
          "excess": 120.34,
          "wrist": 39.78,
          "score": 13.492,
          "ms": 161.9,
          "selected": false
        }
      ],
      "points": [
        [
          483.3,
          454.4
        ],
        [
          462.7,
          488.5
        ],
        [
          422.9,
          487.7
        ],
        [
          403.6,
          452.8
        ],
        [
          424.3,
          418.7
        ],
        [
          464.1,
          419.5
        ]
      ],
      "side": "+Y",
      "after_s": 9.57,
      "release": "steps/08-release.png",
      "after": "steps/08-after.png"
    },
    {
      "policy": "recorded",
      "step": 9,
      "name": "C1_2",
      "layer": 3,
      "radius_mm": 565.0,
      "obstruction": "",
      "planning_ms": 246.0,
      "carry_s": 6.721,
      "wrist_deg": 27.45,
      "candidates": [
        {
          "rank": 0,
          "xy": [
            0.455,
            0.335
          ],
          "layer": 3,
          "yaw": 90,
          "carry": 6.721,
          "lower": 1.09,
          "height": 0.3191,
          "descent_mm": 100.0,
          "travel": 328.59,
          "excess": 59.26,
          "wrist": 27.45,
          "score": 10.604,
          "ms": 101.9,
          "selected": true
        },
        {
          "rank": 1,
          "xy": [
            0.225,
            0.335
          ],
          "layer": 1,
          "yaw": 90,
          "carry": 6.491,
          "lower": 1.711,
          "height": 0.2461,
          "descent_mm": 167.0,
          "travel": 365.19,
          "excess": 66.15,
          "wrist": 42.34,
          "score": 13.025,
          "ms": 143.8,
          "selected": false
        }
      ],
      "points": [
        [
          444.9,
          355.7
        ],
        [
          441.1,
          352.7
        ],
        [
          437.9,
          348.9
        ],
        [
          435.5,
          344.6
        ],
        [
          434.0,
          340.0
        ],
        [
          433.4,
          335.1
        ],
        [
          433.8,
          330.2
        ],
        [
          435.2,
          325.5
        ],
        [
          437.4,
          321.2
        ],
        [
          440.4,
          317.3
        ],
        [
          444.2,
          314.1
        ],
        [
          448.4,
          311.7
        ],
        [
          453.1,
          310.2
        ],
        [
          458.0,
          309.7
        ],
        [
          462.9,
          310.1
        ],
        [
          467.6,
          311.4
        ],
        [
          471.9,
          313.6
        ],
        [
          475.8,
          316.7
        ],
        [
          479.0,
          320.4
        ],
        [
          481.3,
          324.7
        ],
        [
          482.8,
          329.3
        ],
        [
          483.4,
          334.2
        ],
        [
          483.0,
          339.1
        ],
        [
          481.7,
          343.8
        ],
        [
          479.5,
          348.2
        ],
        [
          476.4,
          352.0
        ],
        [
          472.7,
          355.2
        ],
        [
          468.4,
          357.6
        ],
        [
          463.7,
          359.1
        ],
        [
          458.9,
          359.7
        ],
        [
          454.0,
          359.3
        ],
        [
          449.3,
          357.9
        ]
      ],
      "side": "−Y",
      "after_s": 8.91,
      "release": "steps/09-release.png",
      "after": "steps/09-after.png"
    },
    {
      "policy": "recorded",
      "step": 10,
      "name": "B2_2",
      "layer": 2,
      "radius_mm": 579.8,
      "obstruction": "",
      "planning_ms": 336.1,
      "carry_s": 6.567,
      "wrist_deg": 33.77,
      "candidates": [
        {
          "rank": 0,
          "xy": [
            0.345,
            0.466
          ],
          "layer": 2,
          "yaw": 90,
          "carry": 6.567,
          "lower": 1.842,
          "height": 0.2924,
          "descent_mm": 207.0,
          "travel": 367.33,
          "excess": 93.59,
          "wrist": 33.77,
          "score": 10.848,
          "ms": 180.8,
          "selected": true
        },
        {
          "rank": 1,
          "xy": [
            0.295,
            0.341
          ],
          "layer": 2,
          "yaw": 90,
          "carry": 6.606,
          "lower": 1.384,
          "height": 0.2924,
          "descent_mm": 137.0,
          "travel": 368.97,
          "excess": 94.12,
          "wrist": 43.36,
          "score": 15.065,
          "ms": 154.9,
          "selected": false
        }
      ],
      "points": [
        [
          308.6,
          445.5
        ],
        [
          388.6,
          444.8
        ],
        [
          389.0,
          486.8
        ],
        [
          309.0,
          487.5
        ]
      ],
      "side": "+Y",
      "after_s": 10.62,
      "release": "steps/10-release.png",
      "after": "steps/10-after.png"
    },
    {
      "policy": "recorded",
      "step": 11,
      "name": "B6",
      "layer": 2,
      "radius_mm": 509.9,
      "obstruction": "",
      "planning_ms": 304.3,
      "carry_s": 7.014,
      "wrist_deg": 87.27,
      "candidates": [
        {
          "rank": 0,
          "xy": [
            0.38,
            0.34
          ],
          "layer": 2,
          "yaw": 90,
          "carry": 7.014,
          "lower": 1.68,
          "height": 0.3543,
          "descent_mm": 177.0,
          "travel": 423.79,
          "excess": 73.44,
          "wrist": 87.27,
          "score": 9.987,
          "ms": 144.5,
          "selected": true
        },
        {
          "rank": 1,
          "xy": [
            0.24,
            0.455
          ],
          "layer": 1,
          "yaw": 90,
          "carry": 7.325,
          "lower": 2.21,
          "height": 0.3543,
          "descent_mm": 247.0,
          "travel": 493.53,
          "excess": 102.14,
          "wrist": 107.78,
          "score": 18.299,
          "ms": 159.4,
          "selected": false
        }
      ],
      "points": [
        [
          352.8,
          371.3
        ],
        [
          352.0,
          311.3
        ],
        [
          412.0,
          310.6
        ],
        [
          412.8,
          370.6
        ]
      ],
      "side": "−Y",
      "after_s": 10.18,
      "release": "steps/11-release.png",
      "after": "steps/11-after.png"
    },
    {
      "policy": "recorded",
      "step": 12,
      "name": "B3",
      "layer": 4,
      "radius_mm": 632.9,
      "obstruction": "",
      "planning_ms": 323.0,
      "carry_s": 6.856,
      "wrist_deg": 30.79,
      "candidates": [
        {
          "rank": 0,
          "xy": [
            0.441,
            0.454
          ],
          "layer": 4,
          "yaw": 90,
          "carry": 6.856,
          "lower": 1.123,
          "height": 0.333,
          "descent_mm": 100.0,
          "travel": 362.14,
          "excess": 71.71,
          "wrist": 30.79,
          "score": 12.146,
          "ms": 157.8,
          "selected": true
        },
        {
          "rank": 1,
          "xy": [
            0.241,
            0.454
          ],
          "layer": 1,
          "yaw": 90,
          "carry": 6.71,
          "lower": 2.208,
          "height": 0.3,
          "descent_mm": 247.0,
          "travel": 393.88,
          "excess": 119.15,
          "wrist": 38.85,
          "score": 14.093,
          "ms": 164.9,
          "selected": false
        }
      ],
      "points": [
        [
          408.5,
          424.7
        ],
        [
          480.5,
          424.9
        ],
        [
          480.4,
          482.9
        ],
        [
          408.4,
          482.7
        ]
      ],
      "side": "+Y",
      "after_s": 9.73,
      "release": "steps/12-release.png",
      "after": "steps/12-after.png"
    },
    {
      "policy": "recorded",
      "step": 13,
      "name": "H2",
      "layer": 2,
      "radius_mm": 448.2,
      "obstruction": "",
      "planning_ms": 314.9,
      "carry_s": 6.617,
      "wrist_deg": 43.59,
      "candidates": [
        {
          "rank": 0,
          "xy": [
            0.2908,
            0.341
          ],
          "layer": 2,
          "yaw": 90,
          "carry": 6.617,
          "lower": 1.384,
          "height": 0.2934,
          "descent_mm": 137.0,
          "travel": 370.35,
          "excess": 94.51,
          "wrist": 43.59,
          "score": 11.361,
          "ms": 157.8,
          "selected": true
        },
        {
          "rank": 1,
          "xy": [
            0.2408,
            0.456
          ],
          "layer": 1,
          "yaw": 90,
          "carry": 6.739,
          "lower": 2.322,
          "height": 0.3084,
          "descent_mm": 262.0,
          "travel": 395.4,
          "excess": 119.14,
          "wrist": 38.85,
          "score": 17.584,
          "ms": 156.8,
          "selected": false
        }
      ],
      "points": [
        [
          258.3,
          342.4
        ],
        [
          274.5,
          310.4
        ],
        [
          310.2,
          308.5
        ],
        [
          329.8,
          338.5
        ],
        [
          313.6,
          370.4
        ],
        [
          277.8,
          372.3
        ]
      ],
      "side": "−Y",
      "after_s": 10.15,
      "release": "steps/13-release.png",
      "after": "steps/13-after.png"
    },
    {
      "policy": "recorded",
      "step": 14,
      "name": "B1",
      "layer": 3,
      "radius_mm": 584.0,
      "obstruction": "",
      "planning_ms": 379.9,
      "carry_s": 6.579,
      "wrist_deg": 32.74,
      "candidates": [
        {
          "rank": 0,
          "xy": [
            0.35,
            0.4675
          ],
          "layer": 3,
          "yaw": 90,
          "carry": 6.579,
          "lower": 1.63,
          "height": 0.3029,
          "descent_mm": 177.0,
          "travel": 366.39,
          "excess": 89.35,
          "wrist": 32.74,
          "score": 10.539,
          "ms": 172.6,
          "selected": true
        },
        {
          "rank": 1,
          "xy": [
            0.24,
            0.4525
          ],
          "layer": 1,
          "yaw": 90,
          "carry": 6.654,
          "lower": 2.329,
          "height": 0.3029,
          "descent_mm": 262.0,
          "travel": 392.57,
          "excess": 117.55,
          "wrist": 39.29,
          "score": 17.479,
          "ms": 207.0,
          "selected": false
        }
      ],
      "points": [
        [
          385.8,
          490.1
        ],
        [
          315.8,
          490.1
        ],
        [
          315.9,
          445.1
        ],
        [
          385.9,
          445.1
        ]
      ],
      "side": "+Y",
      "after_s": 10.61,
      "release": "steps/14-release.png",
      "after": "steps/14-after.png"
    },
    {
      "policy": "recorded",
      "step": 15,
      "name": "C4_3",
      "layer": 1,
      "radius_mm": 514.4,
      "obstruction": "",
      "planning_ms": 188.5,
      "carry_s": 6.582,
      "wrist_deg": 50.59,
      "candidates": [
        {
          "rank": 0,
          "xy": [
            0.24,
            0.455
          ],
          "layer": 1,
          "yaw": 90,
          "carry": 6.582,
          "lower": 2.327,
          "height": 0.2985,
          "descent_mm": 262.0,
          "travel": 402.75,
          "excess": 98.43,
          "wrist": 50.59,
          "score": 10.282,
          "ms": 188.1,
          "selected": true
        }
      ],
      "points": [
        [
          268.9,
          423.7
        ],
        [
          274.5,
          429.2
        ],
        [
          278.9,
          435.7
        ],
        [
          281.9,
          443.0
        ],
        [
          283.5,
          450.7
        ],
        [
          283.5,
          458.5
        ],
        [
          282.0,
          466.2
        ],
        [
          279.1,
          473.5
        ],
        [
          274.8,
          480.0
        ],
        [
          269.2,
          485.6
        ],
        [
          262.7,
          490.0
        ],
        [
          255.5,
          493.0
        ],
        [
          247.8,
          494.6
        ],
        [
          240.0,
          494.6
        ],
        [
          232.3,
          493.1
        ],
        [
          225.0,
          490.1
        ],
        [
          218.5,
          485.8
        ],
        [
          212.9,
          480.3
        ],
        [
          208.5,
          473.8
        ],
        [
          205.5,
          466.6
        ],
        [
          203.9,
          458.9
        ],
        [
          203.9,
          451.0
        ],
        [
          205.4,
          443.3
        ],
        [
          208.3,
          436.1
        ],
        [
          212.7,
          429.5
        ],
        [
          218.2,
          424.0
        ],
        [
          224.7,
          419.6
        ],
        [
          231.9,
          416.5
        ],
        [
          239.6,
          415.0
        ],
        [
          247.4,
          414.9
        ],
        [
          255.1,
          416.4
        ],
        [
          262.4,
          419.4
        ]
      ],
      "side": "+Y",
      "after_s": 11.43,
      "release": "steps/15-release.png",
      "after": "steps/15-after.png"
    },
    {
      "policy": "recorded",
      "step": 16,
      "name": "C1_3",
      "layer": 1,
      "radius_mm": 403.5,
      "obstruction": "",
      "planning_ms": 197.8,
      "carry_s": 6.951,
      "wrist_deg": 42.11,
      "candidates": [
        {
          "rank": 0,
          "xy": [
            0.225,
            0.335
          ],
          "layer": 1,
          "yaw": 90,
          "carry": 6.951,
          "lower": 2.312,
          "height": 0.3258,
          "descent_mm": 247.0,
          "travel": 382.74,
          "excess": 80.34,
          "wrist": 42.11,
          "score": 10.363,
          "ms": 197.5,
          "selected": true
        }
      ],
      "points": [
        [
          202.5,
          341.5
        ],
        [
          201.9,
          336.6
        ],
        [
          202.4,
          331.7
        ],
        [
          203.7,
          327.0
        ],
        [
          206.0,
          322.7
        ],
        [
          209.0,
          318.8
        ],
        [
          212.8,
          315.7
        ],
        [
          217.1,
          313.3
        ],
        [
          221.7,
          311.8
        ],
        [
          226.6,
          311.3
        ],
        [
          231.5,
          311.7
        ],
        [
          236.2,
          313.0
        ],
        [
          240.5,
          315.3
        ],
        [
          244.4,
          318.3
        ],
        [
          247.5,
          322.1
        ],
        [
          249.9,
          326.4
        ],
        [
          251.4,
          331.0
        ],
        [
          251.9,
          335.9
        ],
        [
          251.5,
          340.8
        ],
        [
          250.2,
          345.5
        ],
        [
          247.9,
          349.8
        ],
        [
          244.9,
          353.7
        ],
        [
          241.1,
          356.8
        ],
        [
          236.8,
          359.2
        ],
        [
          232.2,
          360.7
        ],
        [
          227.3,
          361.2
        ],
        [
          222.4,
          360.8
        ],
        [
          217.7,
          359.5
        ],
        [
          213.3,
          357.2
        ],
        [
          209.5,
          354.2
        ],
        [
          206.4,
          350.4
        ],
        [
          204.0,
          346.1
        ]
      ],
      "side": "−Y",
      "after_s": 6.5,
      "release": "steps/16-release.png",
      "after": "steps/16-after.png"
    },
    {
      "policy": "recorded",
      "step": 17,
      "name": "B2",
      "layer": 4,
      "radius_mm": 582.8,
      "obstruction": "",
      "planning_ms": 265.1,
      "carry_s": 3.611,
      "wrist_deg": 35.83,
      "candidates": [
        {
          "rank": 0,
          "xy": [
            0.35,
            0.466
          ],
          "layer": 4,
          "yaw": 90,
          "carry": 3.611,
          "lower": 1.347,
          "height": 0.3075,
          "descent_mm": 137.0,
          "travel": 168.3,
          "excess": 10.39,
          "wrist": 35.83,
          "score": 5.637,
          "ms": 93.5,
          "selected": true
        },
        {
          "rank": 1,
          "xy": [
            0.245,
            0.456
          ],
          "layer": 2,
          "yaw": 90,
          "carry": 3.506,
          "lower": 1.565,
          "height": 0.2525,
          "descent_mm": 162.0,
          "travel": 146.41,
          "excess": 10.26,
          "wrist": 42.78,
          "score": 8.96,
          "ms": 171.3,
          "selected": false
        }
      ],
      "points": [
        [
          316.2,
          444.8
        ],
        [
          396.2,
          445.8
        ],
        [
          395.7,
          487.8
        ],
        [
          315.7,
          486.8
        ]
      ],
      "side": "+Y",
      "after_s": 9.9,
      "release": "steps/17-release.png",
      "after": "steps/17-after.png"
    },
    {
      "policy": "recorded",
      "step": 18,
      "name": "B4_2",
      "layer": 2,
      "radius_mm": 514.1,
      "obstruction": "",
      "planning_ms": 351.5,
      "carry_s": 6.843,
      "wrist_deg": 38.68,
      "candidates": [
        {
          "rank": 0,
          "xy": [
            0.243,
            0.453
          ],
          "layer": 2,
          "yaw": 90,
          "carry": 6.843,
          "lower": 1.971,
          "height": 0.3283,
          "descent_mm": 217.0,
          "travel": 398.51,
          "excess": 114.11,
          "wrist": 38.68,
          "score": 14.736,
          "ms": 202.4,
          "selected": true
        },
        {
          "rank": 1,
          "xy": [
            0.443,
            0.453
          ],
          "layer": 5,
          "yaw": 90,
          "carry": 7.412,
          "lower": 1.293,
          "height": 0.4013,
          "descent_mm": 100.0,
          "travel": 383.19,
          "excess": 68.77,
          "wrist": 30.72,
          "score": 20.664,
          "ms": 148.7,
          "selected": false
        }
      ],
      "points": [
        [
          213.4,
          486.1
        ],
        [
          212.0,
          420.1
        ],
        [
          278.0,
          418.7
        ],
        [
          279.4,
          484.7
        ]
      ],
      "side": "+Y",
      "after_s": 11.04,
      "release": "steps/18-release.png",
      "after": "steps/18-after.png"
    },
    {
      "policy": "recorded",
      "step": 19,
      "name": "C4_4",
      "layer": 3,
      "radius_mm": 516.8,
      "obstruction": "",
      "planning_ms": 260.8,
      "carry_s": 6.633,
      "wrist_deg": 50.37,
      "candidates": [
        {
          "rank": 0,
          "xy": [
            0.245,
            0.455
          ],
          "layer": 3,
          "yaw": 90,
          "carry": 6.633,
          "lower": 1.436,
          "height": 0.2989,
          "descent_mm": 147.0,
          "travel": 403.86,
          "excess": 99.6,
          "wrist": 50.37,
          "score": 11.625,
          "ms": 260.4,
          "selected": true
        }
      ],
      "points": [
        [
          256.6,
          494.3
        ],
        [
          248.8,
          494.9
        ],
        [
          241.0,
          493.9
        ],
        [
          233.6,
          491.4
        ],
        [
          226.7,
          487.6
        ],
        [
          220.8,
          482.5
        ],
        [
          216.0,
          476.3
        ],
        [
          212.4,
          469.3
        ],
        [
          210.3,
          461.7
        ],
        [
          209.8,
          453.9
        ],
        [
          210.7,
          446.1
        ],
        [
          213.2,
          438.7
        ],
        [
          217.0,
          431.9
        ],
        [
          222.1,
          425.9
        ],
        [
          228.3,
          421.1
        ],
        [
          235.3,
          417.6
        ],
        [
          242.9,
          415.5
        ],
        [
          250.7,
          414.9
        ],
        [
          258.5,
          415.8
        ],
        [
          265.9,
          418.3
        ],
        [
          272.7,
          422.1
        ],
        [
          278.7,
          427.3
        ],
        [
          283.5,
          433.4
        ],
        [
          287.0,
          440.4
        ],
        [
          289.1,
          448.0
        ],
        [
          289.7,
          455.8
        ],
        [
          288.8,
          463.6
        ],
        [
          286.3,
          471.0
        ],
        [
          282.5,
          477.9
        ],
        [
          277.3,
          483.8
        ],
        [
          271.2,
          488.6
        ],
        [
          264.2,
          492.2
        ]
      ],
      "side": "+Y",
      "after_s": 10.52,
      "release": "steps/19-release.png",
      "after": "steps/19-after.png"
    },
    {
      "policy": "recorded",
      "step": 20,
      "name": "B6_2",
      "layer": 4,
      "radius_mm": 519.2,
      "obstruction": "",
      "planning_ms": 394.2,
      "carry_s": 7.156,
      "wrist_deg": 37.82,
      "candidates": [
        {
          "rank": 0,
          "xy": [
            0.25,
            0.455
          ],
          "layer": 4,
          "yaw": 90,
          "carry": 7.156,
          "lower": 1.148,
          "height": 0.3691,
          "descent_mm": 102.0,
          "travel": 405.87,
          "excess": 104.26,
          "wrist": 37.82,
          "score": 15.389,
          "ms": 215.6,
          "selected": true
        },
        {
          "rank": 1,
          "xy": [
            0.295,
            0.34
          ],
          "layer": 3,
          "yaw": 90,
          "carry": 7.119,
          "lower": 1.126,
          "height": 0.3671,
          "descent_mm": 100.0,
          "travel": 382.07,
          "excess": 80.07,
          "wrist": 42.41,
          "score": 18.562,
          "ms": 178.3,
          "selected": false
        }
      ],
      "points": [
        [
          225.0,
          483.1
        ],
        [
          224.3,
          423.1
        ],
        [
          284.3,
          422.5
        ],
        [
          284.9,
          482.4
        ]
      ],
      "side": "+Y",
      "after_s": 10.16,
      "release": "steps/20-release.png",
      "after": "steps/20-after.png"
    },
    {
      "policy": "recorded",
      "step": 21,
      "name": "B3_2",
      "layer": 5,
      "radius_mm": 636.4,
      "obstruction": "",
      "planning_ms": 410.5,
      "carry_s": 7.286,
      "wrist_deg": 30.76,
      "candidates": [
        {
          "rank": 0,
          "xy": [
            0.446,
            0.454
          ],
          "layer": 5,
          "yaw": 90,
          "carry": 7.286,
          "lower": 1.255,
          "height": 0.388,
          "descent_mm": 100.0,
          "travel": 377.73,
          "excess": 68.95,
          "wrist": 30.76,
          "score": 16.72,
          "ms": 189.0,
          "selected": true
        },
        {
          "rank": 1,
          "xy": [
            0.251,
            0.454
          ],
          "layer": 5,
          "yaw": 90,
          "carry": 7.497,
          "lower": 1.228,
          "height": 0.423,
          "descent_mm": 100.0,
          "travel": 411.97,
          "excess": 100.27,
          "wrist": 38.24,
          "score": 18.388,
          "ms": 221.1,
          "selected": false
        }
      ],
      "points": [
        [
          484.5,
          482.5
        ],
        [
          412.5,
          481.8
        ],
        [
          413.0,
          423.8
        ],
        [
          485.0,
          424.5
        ]
      ],
      "side": "+Y",
      "after_s": 9.91,
      "release": "steps/21-release.png",
      "after": "steps/21-after.png"
    },
    {
      "policy": "recorded",
      "step": 22,
      "name": "B5",
      "layer": 6,
      "radius_mm": 633.6,
      "obstruction": "",
      "planning_ms": 141.4,
      "carry_s": 7.642,
      "wrist_deg": 30.78,
      "candidates": [
        {
          "rank": 0,
          "xy": [
            0.443,
            0.453
          ],
          "layer": 6,
          "yaw": 90,
          "carry": 7.642,
          "lower": 1.422,
          "height": 0.4327,
          "descent_mm": 100.0,
          "travel": 392.22,
          "excess": 68.4,
          "wrist": 30.78,
          "score": 17.733,
          "ms": 141.1,
          "selected": true
        }
      ],
      "points": [
        [
          483.3,
          480.1
        ],
        [
          407.3,
          480.6
        ],
        [
          407.0,
          424.6
        ],
        [
          483.0,
          424.1
        ]
      ],
      "side": "+Y",
      "after_s": 10.14,
      "release": "steps/22-release.png",
      "after": "steps/22-after.png"
    },
    {
      "policy": "recorded",
      "step": 23,
      "name": "B5_3",
      "layer": 7,
      "radius_mm": 633.6,
      "obstruction": "",
      "planning_ms": 134.4,
      "carry_s": 7.686,
      "wrist_deg": 28.09,
      "candidates": [
        {
          "rank": 0,
          "xy": [
            0.443,
            0.453
          ],
          "layer": 7,
          "yaw": 90,
          "carry": 7.686,
          "lower": 1.066,
          "height": 0.44,
          "descent_mm": 62.93,
          "travel": 393.51,
          "excess": 66.99,
          "wrist": 28.09,
          "score": 17.73,
          "ms": 134.1,
          "selected": true
        }
      ],
      "points": [
        [
          409.1,
          424.9
        ],
        [
          485.1,
          424.9
        ],
        [
          485.1,
          480.9
        ],
        [
          409.1,
          480.9
        ]
      ],
      "side": "+Y",
      "after_s": 9.8,
      "release": "steps/23-release.png",
      "after": "steps/23-after.png"
    },
    {
      "policy": "recorded",
      "step": 24,
      "name": "C1",
      "layer": 3,
      "radius_mm": 450.1,
      "obstruction": "",
      "planning_ms": 88.0,
      "carry_s": 3.509,
      "wrist_deg": 29.07,
      "candidates": [
        {
          "rank": 0,
          "xy": [
            0.295,
            0.34
          ],
          "layer": 3,
          "yaw": 90,
          "carry": 3.509,
          "lower": 1.411,
          "height": 0.3765,
          "descent_mm": 137.0,
          "travel": 139.97,
          "excess": 8.44,
          "wrist": 29.07,
          "score": 8.112,
          "ms": 87.7,
          "selected": true
        }
      ],
      "points": [
        [
          273.1,
          343.7
        ],
        [
          272.7,
          338.9
        ],
        [
          273.4,
          334.0
        ],
        [
          274.9,
          329.3
        ],
        [
          277.3,
          325.1
        ],
        [
          280.5,
          321.4
        ],
        [
          284.4,
          318.4
        ],
        [
          288.8,
          316.2
        ],
        [
          293.5,
          314.9
        ],
        [
          298.4,
          314.6
        ],
        [
          303.3,
          315.2
        ],
        [
          307.9,
          316.7
        ],
        [
          312.2,
          319.1
        ],
        [
          315.9,
          322.4
        ],
        [
          318.9,
          326.2
        ],
        [
          321.1,
          330.6
        ],
        [
          322.4,
          335.3
        ],
        [
          322.7,
          340.2
        ],
        [
          322.1,
          345.1
        ],
        [
          320.6,
          349.7
        ],
        [
          318.1,
          354.0
        ],
        [
          314.9,
          357.7
        ],
        [
          311.1,
          360.7
        ],
        [
          306.7,
          362.9
        ],
        [
          301.9,
          364.2
        ],
        [
          297.1,
          364.5
        ],
        [
          292.2,
          363.9
        ],
        [
          287.5,
          362.4
        ],
        [
          283.3,
          359.9
        ],
        [
          279.6,
          356.7
        ],
        [
          276.6,
          352.9
        ],
        [
          274.4,
          348.5
        ]
      ],
      "side": "−Y",
      "after_s": 3.13,
      "release": "steps/24-release.png",
      "after": "steps/24-after.png"
    },
    {
      "policy": "recorded",
      "step": 25,
      "name": "C2",
      "layer": 5,
      "radius_mm": 517.5,
      "obstruction": "",
      "planning_ms": 108.9,
      "carry_s": 5.284,
      "wrist_deg": 56.6,
      "candidates": [
        {
          "rank": 0,
          "xy": [
            0.252,
            0.452
          ],
          "layer": 5,
          "yaw": 90,
          "carry": 5.284,
          "lower": 1.235,
          "height": 0.4265,
          "descent_mm": 100.0,
          "travel": 235.77,
          "excess": 12.48,
          "wrist": 56.6,
          "score": 13.645,
          "ms": 108.7,
          "selected": true
        }
      ],
      "points": [
        [
          254.3,
          480.8
        ],
        [
          248.3,
          479.1
        ],
        [
          242.8,
          476.1
        ],
        [
          237.9,
          472.2
        ],
        [
          233.9,
          467.4
        ],
        [
          230.9,
          461.9
        ],
        [
          229.0,
          455.9
        ],
        [
          228.4,
          449.6
        ],
        [
          228.9,
          443.4
        ],
        [
          230.7,
          437.4
        ],
        [
          233.6,
          431.8
        ],
        [
          237.6,
          426.9
        ],
        [
          242.4,
          422.9
        ],
        [
          247.9,
          419.9
        ],
        [
          253.9,
          418.1
        ],
        [
          260.1,
          417.4
        ],
        [
          266.4,
          418.0
        ],
        [
          272.4,
          419.8
        ],
        [
          277.9,
          422.7
        ],
        [
          282.8,
          426.6
        ],
        [
          286.8,
          431.5
        ],
        [
          289.8,
          437.0
        ],
        [
          291.7,
          443.0
        ],
        [
          292.3,
          449.2
        ],
        [
          291.8,
          455.4
        ],
        [
          290.0,
          461.5
        ],
        [
          287.1,
          467.0
        ],
        [
          283.1,
          471.9
        ],
        [
          278.3,
          475.9
        ],
        [
          272.8,
          478.9
        ],
        [
          266.8,
          480.7
        ],
        [
          260.6,
          481.4
        ]
      ],
      "side": "+Y",
      "after_s": 10.9,
      "release": "steps/25-release.png",
      "after": "steps/25-after.png"
    }
  ],
  "overlaps": {
    "recorded": 0,
    "far_first": 6,
    "near_first": 0,
    "layers_far_first": 0
  },
  "drift": 2.1426
}
