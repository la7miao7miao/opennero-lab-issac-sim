"""Run `python -m unittest discover -s tests -v`; no simulator or device access."""
from __future__ import annotations

import ast
import json
import math
import re
import unittest
import xml.etree.ElementTree as ET

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from opennero_sim import asset_spec as spec
from opennero_sim.kinematics import DEFAULT_READY_Q_RAD, URDF_JOINT_LIMITS_RAD, rpy_to_rot


def rotation(quat):
    assert_allclose(np.linalg.norm(quat), 1, rtol=0, atol=1e-7)
    w, x, y, z = quat / np.linalg.norm(quat)
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)],
        [2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)],
        [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)],
    ])


class JointTests(unittest.TestCase):
    def test_named_axes_limits_and_zero_frames(self):
        expected_state_names = tuple(
            name for side in spec.SIDES
            for name in (*(f"{side}.joint{i}.rad" for i in range(1, 8)), f"{side}.gripper.m")
        )
        self.assertEqual(spec.STATE_NAMES, expected_state_names)
        self.assertEqual(len(spec.DOF_NAMES), 19)
        sim = ET.parse(spec.URDF_PATH)
        mapping = spec.DofMap(spec.DOF_NAMES)
        for name, limits in zip(mapping.names, mapping.limits):
            joint = sim.find(f"./joint[@name='{name}']")
            self.assertIsNotNone(joint, f"missing joint {name} in URDF")
            for tag in ("parent", "child", "origin", "axis", "limit"):
                self.assertIsNotNone(joint.find(tag), (name, tag))
            assert_array_equal(limits, [float(joint.find("limit").get(k)) for k in ("lower", "upper")])
        for side in spec.SIDES:
            for j, expected_lim in enumerate(URDF_JOINT_LIMITS_RAD, start=1):
                joint = sim.find(f"./joint[@name='{side}_joint{j}']/limit")
                assert_array_equal([float(joint.get("lower")), float(joint.get("upper"))], expected_lim)
            for name in ("arm_joint", "gripper_flange_joint", "gripper_base_joint"):
                self.assertIsNotNone(sim.find(f"./joint[@name='{side}_{name}']/origin"))

    def test_independent_signs_and_finger_travel(self):
        mapping = spec.DofMap(spec.DOF_NAMES[::-1])
        q = np.arange(16) / 20
        q[[7, 15]] = [.024, .10]
        dofs = dict(zip(mapping.names, mapping.to_dofs(q)))
        zero = dict(zip(mapping.names, mapping.to_dofs(np.zeros(16))))
        for start, side in [(0, 'left'), (8, 'right')]:
            for j in range(7):
                name = f'{side}_joint{j+1}'
                self.assertEqual(dofs[name], q[start+j])
                self.assertEqual(zero[name], 0)
            for finger, scale in [(1, .5), (2, -.5)]:
                name = f'{side}_gripper_joint{finger}'
                self.assertEqual(dofs[name], scale * q[start+7])
                self.assertEqual(zero[name], 0)
            assert_array_equal(spec.READY_Q16[start:start+7], DEFAULT_READY_Q_RAD[side])
        self.assertEqual(dofs['top_camera_stand_joint'], spec.TOP_JOINT_RAD)

    def test_permuted_round_trip_and_clamping(self):
        rng = np.random.default_rng(0)
        lo, hi = spec.LIMITS_16D.T
        for _ in range(16):
            mapping = spec.DofMap(rng.permutation(spec.DOF_NAMES))
            for q in [lo, hi, spec.READY_Q16, *rng.uniform(lo, hi, (64, 16)), *rng.normal(0, 5, (8, 16))]:
                dofs = mapping.to_dofs(q)
                self.assertTrue(np.all(dofs >= mapping.limits[:, 0]))
                self.assertTrue(np.all(dofs <= mapping.limits[:, 1]))
                assert_array_equal(mapping.from_dofs(dofs), np.clip(q, lo, hi))

    def test_asymmetric_feedback_is_not_clamped(self):
        mapping = spec.DofMap(spec.DOF_NAMES)
        q = mapping.to_dofs(spec.READY_Q16)
        q[mapping.fingers] = [[.023, -.014], [.051, -.05]]
        q[mapping.arm[0]] = -3.0
        assert_allclose(mapping.from_dofs(q)[[0, 7, 15]], [-3., .037, .101])

    def test_malformed_input(self):
        names = spec.DOF_NAMES
        for invalid in (names[:-1], names + names[:1], (*names[1:], 'unknown')):
            with self.assertRaises(ValueError):
                spec.DofMap(invalid)
        mapping = spec.DofMap(names)
        for convert, n in [(mapping.to_dofs, 16), (mapping.from_dofs, 19)]:
            for invalid in [np.zeros(n+1), np.zeros((1, n)), np.full(n, np.nan), np.full(n, np.inf)]:
                with self.assertRaises(ValueError):
                    convert(invalid)


class StageTests(unittest.TestCase):
    def test_tray_texture_trial_tones_and_label_contrast(self):
        from PIL import Image

        textures = spec.TRAY_USD.parent / 'textures'
        with Image.open(textures / 'kraft_fiber_srgb.jpg') as image:
            kraft = np.asarray(image.convert('RGB'))
        # Camera-relative trial in encoded sRGB, not recovered reflectance.
        assert_allclose(kraft.mean(axis=(0, 1)), (124., 93., 62.), atol=1.5)
        self.assertTrue(np.all(kraft.std(axis=(0, 1)) > 2.))

        labels = []
        for name in ('bars', 'soft'):
            with Image.open(textures / f'tray_label_{name}.png') as image:
                labels.append(np.asarray(image.convert('L')))
        dark_bars, soft_bars = (np.ptp(np.percentile(label, (2., 98.))) for label in labels)
        self.assertGreater(dark_bars, 2. * soft_bars)
        self.assertGreater(soft_bars, 12.)

    def test_five_tier_rack_preserves_fixed_task_clearance(self):
        from opennero_sim.verify_asset import verify_static

        report = verify_static()["workcell"]
        tiers = report["rack_deck_collider_bounds_m"]
        self.assertEqual(len(tiers), 5)
        assert_allclose(tiers["ShelfTop"], ((.420, -.420, .186), (.820, .420, .210)), atol=1e-7)
        for bounds in tiers.values():
            assert_allclose(np.asarray(bounds)[:, :2], ((.420, -.420), (.820, .420)), atol=1e-7)
        assert_allclose(sorted(bound[1][2] for bound in tiers.values()), (-.551, -.340, -.085, .210, .740), atol=1e-7)
        self.assertAlmostEqual(report["rack_floor_m"], -.605)
        self.assertEqual(set(report["rack_fixed_pose_clearance"]), {"READY", "f0", "f390"})
        for metrics in report["rack_fixed_pose_clearance"].values():
            self.assertGreater(metrics["minimum_aabb_gap_m"], .05)
            self.assertGreater(metrics["workcell_decor_min_gap_m"], .005)
            self.assertLess(max(metrics["overview_ndc_max_abs_xy"]), .95)
        decor = report["workcell_decor"]
        self.assertGreaterEqual(decor["upper_tier_drink_count"], 10)
        self.assertLessEqual(decor["upper_tier_drink_count"], 12)
        self.assertAlmostEqual(decor["robot_stand_bounds_m"][0][2], -.605, places=6)
        shell = report["lab_shell"]
        self.assertAlmostEqual(shell["ceiling_bottom_z_m"], 2.595, places=5)
        self.assertAlmostEqual(shell["sky_backdrop_y_m"], -2.80, places=5)
        self.assertEqual(len(report["nominal_lighting"]["ceiling_lights"]), 4)
        self.assertGreaterEqual(len(shell["textures"]), 4)

    def test_active_and_display_bottle_composition(self):
        from pxr import Usd

        from opennero_sim.verify_asset import verify_static

        for variant in spec.BOTTLE_SPECS:
            others = [name for name in spec.BOTTLE_SPECS if name != variant]
            for include_display in (True, False):
                with self.subTest(active=variant, displays=include_display):
                    report = verify_static(variant, include_display)["workcell"]["bottles"]
                    self.assertEqual(set(report), set(spec.BOTTLE_SPECS) if include_display else {variant})
                    self.assertEqual(report[variant]["path"], "/World/BlueBottle")
                    self.assertTrue(report[variant]["active"])
                    assert_allclose(report[variant]["spawn_m"], (.635, -.229, .211))
                    if include_display:
                        for display, y in zip(others, (.215, .315), strict=True):
                            self.assertEqual(report[display]["path"], f"/World/Bottle_{display}")
                            self.assertFalse(report[display]["active"])
                            assert_allclose(report[display]["spawn_m"], (.635, y, .211))
                    for name, recorded in report.items():
                        usd = Usd.Stage.Open(str(spec.BOTTLE_SPECS[name].usd_path))
                        self.assertEqual(recorded["collider_count"], 6)
                        self.assertAlmostEqual(recorded["mass_kg"], usd.GetDefaultPrim().GetAttribute("physics:mass").Get())


class CameraTests(unittest.TestCase):
    def test_wrist_usda_composition_and_ros_axes(self):
        text = spec.BRACKET_PATH.read_text()
        self.assertIn('metersPerUnit = 1.0', text)
        block = text.split('def Xform "d405_optical_center"')[1].split('}')[0]

        def op(key):
            return ast.literal_eval(re.search(rf'xformOp:{key} = (\(.*?\))', block).group(1))

        bracket = rotation(spec.BRACKET_QUAT_WXYZ)
        xyz = bracket @ op('translate') + spec.BRACKET_XYZ_M
        usd = bracket @ rotation(op('orient'))
        cad = json.loads(spec.EXTRINSICS_PATH.read_text())
        cad_mounts = cad['open_nero_gripper_base_relative_m']
        r_z_pi = np.diag([-1, -1, 1])
        original_bracket = cad_mounts['bracket_origin_in_gripper_base']
        wrist = cad_mounts['d405_optical_center_in_gripper_base']
        assert_allclose(spec.BRACKET_XYZ_M, r_z_pi @ original_bracket['xyz'], atol=1e-8)
        assert_allclose(bracket, r_z_pi @ rotation(original_bracket['quat_wxyz']), atol=1e-8)
        ros = r_z_pi @ rotation(wrist['ros_optical_quat_wxyz'])
        eye_offset = np.array([0., spec.WRIST_RGB_EYE_Y_OFFSET_M, 0.])
        for side in spec.SIDES:
            cam = spec.CAMERAS[f'{side}_wrist']
            self.assertEqual(cam.parent_link, f'{side}_gripper_base')
            self.assertLess(cam.xyz_m[0], 0.)
            self.assertIn('ep081 preview_only', cam.provenance)
            self.assertIn('not a full hand-eye calibration', cam.provenance)
            assert_allclose(cam.xyz_m, xyz + eye_offset, atol=1e-6)
            assert_allclose(cam.xyz_m, r_z_pi @ wrist['xyz'] + eye_offset, atol=1e-8)
            assert_allclose(cam.xyz_m, (-.066106, .009, .036567), atol=1e-6)
            assert_allclose(rotation(cam.quat_wxyz), r_z_pi @ rotation(wrist['usd_cam_quat_wxyz']), atol=1e-8)
            R = rotation(cam.quat_wxyz)
            assert_allclose(R, usd, atol=2e-7)
            assert_allclose(R, ros @ np.diag([1, -1, -1]), atol=2e-7)
            tilt = math.radians(20)
            assert_allclose(-R[:, 2], [math.sin(tilt), 0, math.cos(tilt)], atol=2e-7)
            assert_allclose(R[:, 1], [-math.cos(tilt), 0, math.sin(tilt)], atol=2e-7)

    def test_d405_housing_faces_forward_and_seats_on_mount(self):
        text = spec.BRACKET_PATH.read_text()
        mount = text.split('def Xform "d405_mount_center"')[1].split('}')[0]
        rear_in_bracket = ast.literal_eval(re.search(r'xformOp:translate = (\(.*?\))', mount).group(1))
        rear = rotation(spec.BRACKET_QUAT_WXYZ) @ rear_in_bracket + spec.BRACKET_XYZ_M
        housing = rotation(spec.D405_BODY_QUAT_WXYZ)
        self.assertAlmostEqual(np.linalg.det(housing), 1.0)
        eye_offset = np.array([0., spec.WRIST_RGB_EYE_Y_OFFSET_M, 0.])
        for side in spec.SIDES:
            cam = spec.CAMERAS[f'{side}_wrist']
            optical = rotation(cam.quat_wxyz)
            assert_allclose(housing[:, 2], -optical[:, 2], atol=1e-8)
            assert_allclose(housing[:, 1], optical[:, 1], atol=1e-8)
            # Housing stays centered on the CAD optical proxy while the RGB eye sits +9 mm in gripper Y.
            assert_allclose(spec.D405_BODY_XYZ_M, np.asarray(cam.xyz_m) - eye_offset - .0038 * optical[:, 2], atol=1e-8)
        assert_allclose(spec.D405_BODY_XYZ_M - .023 * housing[:, 2], rear, atol=1e-6)

    def test_workcell_source_assets_exist(self):
        bottles = tuple(b.usd_path for b in spec.BOTTLE_SPECS.values())
        for path in (spec.SHELF_ROOM_USD, spec.TRAY_USD, spec.D405_STL_PATH, *bottles):
            self.assertTrue(path.is_file(), path)

    def test_bottle_mass_and_com_randomization(self):
        for variant, bottle in spec.BOTTLE_SPECS.items():
            with self.subTest(variant=variant):
                rng = np.random.default_rng(42)
                samples = [spec.sample_bottle_mass_and_com(variant, rng) for _ in range(512)]
                self.assertEqual(samples[0], spec.sample_bottle_mass_and_com(variant, np.random.default_rng(42)))
                mass = np.array([mass for mass, _ in samples])
                com = np.array([xyz for _, xyz in samples])
                span = bottle.full_mass_kg - bottle.empty_mass_kg
                self.assertTrue(np.all((mass >= bottle.empty_mass_kg) & (mass <= bottle.full_mass_kg)))
                self.assertLess(mass.min(), bottle.empty_mass_kg + .03 * span)
                self.assertGreater(mass.max(), bottle.full_mass_kg - .03 * span)
                assert_allclose(com[:, :2], 0.)
                self.assertTrue(np.all((com[:, 2] >= .025) & (com[:, 2] <= .55 * bottle.height_m)))
                self.assertLess(np.median(com[(mass - bottle.empty_mass_kg) < .4 * span, 2]),
                                np.median(com[mass > bottle.full_mass_kg - .2 * span, 2]))

    def test_top_mount_chain_and_view_direction(self):
        cam = spec.CAMERAS['top']
        self.assertEqual(cam.parent_link, 'base_link')
        self.assertIn('ep081 preview_only', cam.provenance)
        self.assertIn('not a full hand-eye calibration', cam.provenance)
        pitch_deg = 38.90896126476573
        pitch = math.radians(pitch_deg)
        self.assertAlmostEqual(spec.TOP_PITCH_RAD, pitch, places=12)
        self.assertAlmostEqual(spec.TOP_JOINT_RAD, 1.57 - .5445 - pitch, places=12)
        stand = rpy_to_rot(0, -.5445 - spec.TOP_JOINT_RAD, 0)
        body = stand @ rpy_to_rot(0, 1.57, 0)
        screw = [.067, 0, .642] + stand @ [-.0124, 0, -.04]
        assert_allclose(cam.xyz_m, screw + body @ [.0106, .0325, .0125], atol=1e-12)
        assert_allclose(cam.xyz_m, (.10640839358060734, .0325, .6102770953452112), atol=2e-6)
        R = rotation(cam.quat_wxyz)
        # Zero yaw (R[0,0]==0), optical pitch down 38.909 deg, small ~0.47 deg roll.
        self.assertAlmostEqual(R[0, 0], 0., places=12)
        self.assertAlmostEqual(-R[2, 2], -math.sin(pitch), places=9)
        roll_deg = math.degrees(math.atan2(-R[2, 0], -R[1, 0]))
        self.assertAlmostEqual(roll_deg, .466969, places=4)
        self.assertGreater(float((-R[:, 2]) @ body[:, 0]), math.cos(math.radians(.5)))

    @unittest.skipUnless(spec.DATASET is not None and spec.DATASET.is_dir(), 'training dataset not mounted')
    def test_policy_schema_and_recorded_native_rgb(self):
        meta = json.loads((spec.DATASET / 'meta/info.json').read_text())
        for key in ('observation.state', 'action'):
            self.assertEqual(meta['features'][key]['names'], list(spec.STATE_NAMES))
        for key, cam in spec.CAMERAS.items():
            w, h = cam.resolution
            self.assertEqual(meta['features'][f'observation.images.{key}']['shape'], [h, w, 3])
            path = spec.DATASET / f'provenance/rgbd/episode_000000/{key}.pairs.jsonl'
            with path.open() as src:
                row = json.loads(src.readline())
            self.assertEqual(row['device_serial'], cam.serial)
            rgb = row['profile']['native_rgb']
            self.assertEqual((rgb['width'], rgb['height'], rgb['fps']), (w, h, cam.fps))
            self.assertEqual(rgb['intrinsics'], dict(focal=[cam.fx, cam.fy], principal=[cam.cx, cam.cy],
                                                     model=cam.distortion_model, coeffs=list(cam.coeffs)))


if __name__ == '__main__':
    unittest.main()
