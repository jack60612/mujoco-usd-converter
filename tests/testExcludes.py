# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import pathlib
import tempfile
from itertools import combinations

import mujoco
import usdex.core
import usdex.test
from pxr import Sdf, Tf, Usd, UsdPhysics

import mujoco_usd_converter
from tests.util.ConverterTestCase import ConverterTestCase


class TestExcludes(ConverterTestCase):

    def test_contact_excludes(self):
        model_path = pathlib.Path("./tests/data/contact_excludes.xml")
        model_name = model_path.stem

        with usdex.test.ScopedDiagnosticChecker(
            self,
            [(Tf.TF_DIAGNOSTIC_WARNING_TYPE, ".*Contact exclude cannot refer to the same body 'world'")],
            level=usdex.core.DiagnosticsLevel.eWarning,
        ):
            asset: Sdf.AssetPath = mujoco_usd_converter.Converter().convert(model_path, self.tmpDir())
        stage = Usd.Stage.Open(asset.path)
        self.assertIsValidUsd(stage)

        # Test that the exclude is applied to the bodies
        body1 = stage.GetPrimAtPath(f"/{model_name}/Geometry/no_collide_A")
        self.assertTrue(body1.IsValid())
        self.assertTrue(body1.HasAPI(UsdPhysics.FilteredPairsAPI))
        filtered_pairs_api = UsdPhysics.FilteredPairsAPI(body1)
        self.assertEqual(len(filtered_pairs_api.GetFilteredPairsRel().GetTargets()), 2)
        self.assertEqual(filtered_pairs_api.GetFilteredPairsRel().GetTargets()[0], f"/{model_name}/Geometry/no_collide_B")
        self.assertEqual(filtered_pairs_api.GetFilteredPairsRel().GetTargets()[1], f"/{model_name}/Geometry/no_collide_C")

        body2 = stage.GetPrimAtPath(f"/{model_name}/Geometry/no_collide_B")
        self.assertTrue(body2.IsValid())
        self.assertTrue(body2.HasAPI(UsdPhysics.FilteredPairsAPI))
        filtered_pairs_api = UsdPhysics.FilteredPairsAPI(body2)
        self.assertEqual(len(filtered_pairs_api.GetFilteredPairsRel().GetTargets()), 1)
        self.assertEqual(filtered_pairs_api.GetFilteredPairsRel().GetTargets()[0], f"/{model_name}/Geometry/no_collide_C")

        # Test that the exclude is not applied to the bodies
        body3 = stage.GetPrimAtPath(f"/{model_name}/Geometry/no_collide_C")
        self.assertTrue(body3.IsValid())
        self.assertFalse(body3.HasAPI(UsdPhysics.FilteredPairsAPI))

    def test_collision_masks(self):
        model_path = pathlib.Path(self.tmpDir()) / "collision_masks.xml"
        model_path.write_text(
            """<mujoco model="collision_masks">
              <default><geom size="0.1"/></default>
              <worldbody>
                <body name="a">
                  <freejoint/>
                  <geom name="default_a"/>
                  <geom name="sender" contype="2" conaffinity="0"/>
                  <geom name="high_sender" contype="-2147483648" conaffinity="0"/>
                </body>
                <body name="b">
                  <freejoint/>
                  <geom contype="0" conaffinity="2"/>
                  <geom name="bit4_b" contype="4" conaffinity="4"/>
                </body>
                <body name="c">
                  <freejoint/>
                  <geom name="high_receiver" contype="0" conaffinity="-2147483648"/>
                  <geom name="negative_sender" contype="-1" conaffinity="0"/>
                  <geom name="bit4_c" contype="4" conaffinity="4"/>
                </body>
                <body name="d">
                  <freejoint/>
                  <geom name="default_d"/>
                  <geom name="visual" contype="0" conaffinity="0"/>
                </body>
              </worldbody>
              <contact><exclude body1="a" body2="d"/></contact>
            </mujoco>"""
        )
        model = mujoco.MjModel.from_xml_path(str(model_path))
        asset = mujoco_usd_converter.Converter().convert(model_path, self.tmpDir("converted"))
        stage = Usd.Stage.Open(asset.path)
        self.assertIsValidUsd(stage)

        paths = {}
        for geom_id in range(model.ngeom):
            geom_name = model.geom(geom_id).name
            body_name = model.body(int(model.geom_bodyid[geom_id])).name
            body = stage.GetPrimAtPath(f"/collision_masks/Geometry/{body_name}")
            if geom_name:
                prim = body.GetChild(geom_name)
            else:
                # The unnamed geom shares a body with a named geom.
                unnamed = [child for child in body.GetChildren() if child.GetName() != "bit4_b"]
                self.assertEqual(len(unnamed), 1)
                prim = unnamed[0]
            self.assertTrue(prim.IsValid())
            if model.geom_contype[geom_id] or model.geom_conaffinity[geom_id]:
                self.assertTrue(prim.HasAPI(UsdPhysics.CollisionAPI))
                for name, values in (("contype", model.geom_contype), ("conaffinity", model.geom_conaffinity)):
                    attr = prim.GetAttribute(f"mjc:{name}")
                    self.assertTrue(attr.IsCustom())
                    self.assertEqual(attr.GetTypeName(), Sdf.ValueTypeNames.Int)
                    self.assertEqual(attr.Get(), int(values[geom_id]))
                    self.assertTrue(any("Physics" in str(prop.layer.identifier) for prop in attr.GetPropertyStack()))
                self.assertFalse(prim.HasAPI(UsdPhysics.FilteredPairsAPI))
                paths[geom_id] = prim.GetPath()
            else:
                self.assertFalse(prim.HasAPI(UsdPhysics.CollisionAPI))
                self.assertFalse(prim.HasAPI(UsdPhysics.FilteredPairsAPI))
                self.assertFalse(prim.HasAttribute("mjc:contype"))
                self.assertFalse(prim.HasAttribute("mjc:conaffinity"))

        filters = []
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.FilteredPairsAPI):
                for target in UsdPhysics.FilteredPairsAPI(prim).GetFilteredPairsRel().GetTargets():
                    self.assertNotEqual(prim.GetPath(), target)
                    filters.append((prim.GetPath(), target))

        body_a = stage.GetPrimAtPath("/collision_masks/Geometry/a")
        body_d = stage.GetPrimAtPath("/collision_masks/Geometry/d")
        self.assertEqual(UsdPhysics.FilteredPairsAPI(body_a).GetFilteredPairsRel().GetTargets(), [body_d.GetPath()])

        expected = set()
        actual = set()
        for i, j in combinations(paths, 2):
            if model.geom_bodyid[i] == model.geom_bodyid[j]:
                continue
            bodies = {model.body(int(model.geom_bodyid[k])).name for k in (i, j)}
            eligible = (int(model.geom_contype[i]) & int(model.geom_conaffinity[j])) or (int(model.geom_contype[j]) & int(model.geom_conaffinity[i]))
            if eligible and bodies != {"a", "d"}:
                expected.add((i, j))
            prim_i = stage.GetPrimAtPath(paths[i])
            prim_j = stage.GetPrimAtPath(paths[j])
            usd_eligible = (prim_i.GetAttribute("mjc:contype").Get() & prim_j.GetAttribute("mjc:conaffinity").Get()) or (
                prim_j.GetAttribute("mjc:contype").Get() & prim_i.GetAttribute("mjc:conaffinity").Get()
            )
            if usd_eligible and not any(
                (paths[i].HasPrefix(source) and paths[j].HasPrefix(target)) or (paths[j].HasPrefix(source) and paths[i].HasPrefix(target))
                for source, target in filters
            ):
                actual.add((i, j))
        self.assertEqual(actual, expected)

    def test_default_collision_masks_need_no_filters(self):
        model_path = pathlib.Path(self.tmpDir()) / "default_masks.xml"
        model_path.write_text(
            """<mujoco model="default_masks">
              <worldbody>
                <body name="a"><geom name="first" size="0.1"/><geom size="0.1"/></body>
                <body name="b"><geom name="second" size="0.1"/></body>
              </worldbody>
            </mujoco>"""
        )
        asset = mujoco_usd_converter.Converter().convert(model_path, self.tmpDir("converted"))
        stage = Usd.Stage.Open(asset.path)
        self.assertIsValidUsd(stage)
        colliders = [prim for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.CollisionAPI)]
        self.assertEqual(len(colliders), 3)
        self.assertTrue(all(not prim.HasAPI(UsdPhysics.FilteredPairsAPI) for prim in colliders))
        for prim in colliders:
            self.assertEqual(prim.GetAttribute("mjc:contype").Get(), 1)
            self.assertEqual(prim.GetAttribute("mjc:conaffinity").Get(), 1)

    def test_static_body_excludes_target_only_owned_colliders(self):
        model_path = pathlib.Path(self.tmpDir()) / "static_excludes.xml"
        model_path.write_text(
            """<mujoco model="static_excludes">
              <default><geom type="sphere" size="0.1"/></default>
              <worldbody>
                <body name="a">
                  <geom name="a1"/><geom name="a2" pos="0.3 0 0"/>
                  <geom name="visual" contype="0" conaffinity="0"/>
                  <body name="moving_descendant" pos="0 0 1">
                    <joint type="hinge"/><geom name="descendant_geom"/>
                  </body>
                </body>
                <body name="b" pos="1 0 0">
                  <freejoint/><geom name="b1"/><geom name="b2" pos="0.3 0 0"/>
                  <body name="dynamic_child" pos="0 0 1">
                    <joint type="hinge"/><geom name="dynamic_child_geom"/>
                  </body>
                </body>
                <body name="c" pos="2 0 0">
                  <geom name="c1"/><geom name="c2" pos="0.3 0 0"/>
                </body>
                <body name="empty" pos="3 0 0">
                  <body name="empty_child">
                    <joint type="hinge"/><geom name="empty_child_geom"/>
                  </body>
                </body>
              </worldbody>
              <contact>
                <exclude body1="a" body2="b"/>
                <exclude body1="b" body2="c"/>
                <exclude body1="a" body2="c"/>
                <exclude body1="empty" body2="b"/>
                <exclude body1="b" body2="empty"/>
              </contact>
            </mujoco>"""
        )
        model = mujoco.MjModel.from_xml_path(str(model_path))
        asset = mujoco_usd_converter.Converter().convert(model_path, self.tmpDir("converted"))
        stage = Usd.Stage.Open(asset.path)
        self.assertIsValidUsd(stage)
        colliders = {prim.GetPath(): prim for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.CollisionAPI)}
        geom_ids = {path: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, prim.GetName()) for path, prim in colliders.items()}

        def endpoint_geoms(path):
            prim = stage.GetPrimAtPath(path)
            self.assertTrue(prim.HasAPI(UsdPhysics.CollisionAPI) or prim.HasAPI(UsdPhysics.RigidBodyAPI))
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                return [geom_ids[path]]
            # A rigid body endpoint owns its direct colliders, not nested
            # separately represented bodies, even when those bodies are welded.
            return [geom_id for geom_path, geom_id in geom_ids.items() if geom_path.GetParentPath() == path]

        actual = set()
        for prim in stage.Traverse():
            if not prim.HasAPI(UsdPhysics.FilteredPairsAPI):
                continue
            source_geoms = endpoint_geoms(prim.GetPath())
            for target in UsdPhysics.FilteredPairsAPI(prim).GetFilteredPairsRel().GetTargets():
                for first in source_geoms:
                    for second in endpoint_geoms(target):
                        actual.add(frozenset((first, second)))
        excluded_bodies = {frozenset((int(signature) >> 16, int(signature) & 0xFFFF)) for signature in model.exclude_signature}

        def implicitly_filtered(first, second):
            body_a, body_b = int(model.geom_bodyid[first]), int(model.geom_bodyid[second])
            weld_a, weld_b = int(model.body_weldid[body_a]), int(model.body_weldid[body_b])
            return (
                weld_a != 0
                and weld_b != 0
                and weld_a != weld_b
                and (
                    model.body_weldid[model.body_parentid[weld_a]] == weld_b
                    or model.body_weldid[model.body_parentid[weld_b]] == weld_a
                )
            )

        expected = {
            frozenset((first, second))
            for first, second in combinations(geom_ids.values(), 2)
            if frozenset((int(model.geom_bodyid[first]), int(model.geom_bodyid[second]))) in excluded_bodies
            or implicitly_filtered(first, second)
        }
        self.assertEqual(actual, expected)
        root = "/static_excludes/Geometry"
        for name in ("a", "c", "empty"):
            self.assertFalse(stage.GetPrimAtPath(f"{root}/{name}").HasAPI(UsdPhysics.FilteredPairsAPI))
        self.assertTrue(stage.GetPrimAtPath(f"{root}/b").HasAPI(UsdPhysics.FilteredPairsAPI))
        for name in ("a/moving_descendant", "b/dynamic_child", "empty/empty_child"):
            self.assertFalse(stage.GetPrimAtPath(f"{root}/{name}").HasAPI(UsdPhysics.FilteredPairsAPI))

    def assert_native_contacts(self, model_path, expected, *, pair_warning=False, release=False):
        try:
            import newton
            from newton.solvers import SolverMuJoCo
        except ModuleNotFoundError as exc:
            if exc.name != "newton":
                raise
            self.skipTest("Newton is not installed")

        source = mujoco.MjModel.from_xml_path(str(model_path))
        warnings = [(Tf.TF_DIAGNOSTIC_WARNING_TYPE, ".*explicit contact pair material properties.*")]
        with usdex.test.ScopedDiagnosticChecker(
            self, warnings if pair_warning else [], level=usdex.core.DiagnosticsLevel.eWarning
        ):
            asset = mujoco_usd_converter.Converter().convert(model_path, tempfile.mkdtemp(prefix="converted-", dir=self.tmpDir()))
        stage = Usd.Stage.Open(asset.path)
        for prim in stage.Traverse():
            if prim.IsA(UsdPhysics.Joint):
                self.assertTrue(UsdPhysics.Joint(prim).GetCollisionEnabledAttr().Get(), str(prim.GetPath()))

        builder = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(builder)
        builder.add_usd(asset.path, enable_self_collisions=True)
        newton_model = builder.finalize(device="cpu")
        solver = SolverMuJoCo(newton_model, use_mujoco_contacts=True, use_mujoco_cpu=True)
        converted = solver.mj_model
        mapping = solver.mjc_geom_to_newton_shape.numpy()[0]
        source_data = mujoco.MjData(source)
        converted_data = mujoco.MjData(converted)
        if release:
            # SolverMuJoCo may add its own root welds; release only the
            # imported equality, not these auxiliary constraints.
            equality_map = solver.mjc_eq_to_newton_eq.numpy()[0]
            authored_equalities = [i for i, target in enumerate(equality_map) if target >= 0]
            self.assertEqual(len(authored_equalities), source.neq)
        for active in ((True, False) if release else (True,)):
            if release:
                source_data.eq_active[:] = active
                converted_data.eq_active[authored_equalities] = active
            mujoco.mj_forward(source, source_data)
            mujoco.mj_forward(converted, converted_data)
            source_contacts = {
                frozenset((source.geom(c.geom1).name, source.geom(c.geom2).name))
                for c in source_data.contact[: source_data.ncon]
            }
            converted_contacts = {
                frozenset(
                    (
                        newton_model.shape_label[int(mapping[c.geom1])].rsplit("/", 1)[-1],
                        newton_model.shape_label[int(mapping[c.geom2])].rsplit("/", 1)[-1],
                    )
                )
                for c in converted_data.contact[: converted_data.ncon]
            }
            self.assertEqual(source_contacts, expected)
            self.assertEqual(converted_contacts, expected)

    def make_compound_pair(self):
        path = pathlib.Path(self.tmpDir()) / "compound_pair.xml"
        path.write_text(
            """<mujoco model="compound_pair">
              <default><geom type="sphere" size=".1" mass="1"/></default>
              <worldbody>
                <body name="a"><freejoint/><geom name="a1"/><geom name="a2"/></body>
                <body name="b" pos=".05 0 0"><freejoint/><geom name="b1"/><geom name="b2"/></body>
              </worldbody>
              <contact><exclude body1="a" body2="b"/><pair geom1="a1" geom2="b1"/></contact>
            </mujoco>"""
        )
        return path

    def assert_authored_geom_filters(self, path, pairs):
        with usdex.test.ScopedDiagnosticChecker(
            self,
            [(Tf.TF_DIAGNOSTIC_WARNING_TYPE, ".*explicit contact pair material properties.*")],
            level=usdex.core.DiagnosticsLevel.eWarning,
        ):
            asset = mujoco_usd_converter.Converter().convert(path, tempfile.mkdtemp(prefix="converted-", dir=self.tmpDir()))
        stage = Usd.Stage.Open(asset.path)
        colliders = {prim.GetName(): prim for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.CollisionAPI)}
        actual = {
            frozenset((prim.GetPath(), target))
            for prim in stage.Traverse()
            if prim.HasAPI(UsdPhysics.FilteredPairsAPI)
            for target in UsdPhysics.FilteredPairsAPI(prim).GetFilteredPairsRel().GetTargets()
        }
        expected = {
            frozenset((colliders[first].GetPath(), colliders[second].GetPath()))
            for first, second in pairs
        }
        self.assertEqual(actual, expected)

    def test_compound_explicit_pair_authors_only_other_geom_filters(self):
        self.assert_authored_geom_filters(self.make_compound_pair(), (("a1", "b2"), ("a2", "b1"), ("a2", "b2")))

    def test_compound_explicit_pair_overrides_body_exclude(self):
        path = self.make_compound_pair()
        self.assert_native_contacts(path, {frozenset(("a1", "b1"))}, pair_warning=True)

    def test_explicit_pair_overrides_parent_filter(self):
        path = pathlib.Path(self.tmpDir()) / "parent_pair.xml"
        path.write_text(
            """<mujoco model="parent_pair">
              <default><geom type="sphere" size=".1" mass="1"/></default>
              <worldbody><body name="parent"><freejoint/>
                <geom name="allowed"/><geom name="blocked"/>
                <body name="child" pos=".05 0 0"><joint type="hinge"/><geom name="child_geom"/></body>
              </body></worldbody>
              <contact><exclude body1="parent" body2="child"/><pair geom1="allowed" geom2="child_geom"/></contact>
            </mujoco>"""
        )
        self.assert_native_contacts(path, {frozenset(("allowed", "child_geom"))}, pair_warning=True)

    def test_explicit_pair_overrides_weld_group_parent_filter(self):
        path = pathlib.Path(self.tmpDir()) / "weld_group_pair.xml"
        path.write_text(
            """<mujoco model="weld_group_pair">
              <default><geom type="sphere" size=".1" mass="1"/></default>
              <worldbody><body name="parent"><freejoint/><geom name="parent_geom"/>
                <body name="weld"><geom name="allowed"/><geom name="blocked"/></body>
                <body name="child" pos=".05 0 0"><joint type="hinge"/><geom name="child_geom"/></body>
              </body></worldbody>
              <contact><pair geom1="allowed" geom2="child_geom"/></contact>
            </mujoco>"""
        )
        self.assert_native_contacts(path, {frozenset(("allowed", "child_geom"))}, pair_warning=True)

    def make_weld_groups(self, disabled):
        path = pathlib.Path(self.tmpDir()) / "weld_groups.xml"
        option = '<option><flag filterparent="disable"/></option>' if disabled else ""
        path.write_text(
            f"""<mujoco model="weld_groups">{option}
              <default><geom type="sphere" size=".1" mass="1"/></default>
              <worldbody><geom name="world_geom"/>
                <body name="root"><freejoint/><geom name="root_geom"/>
                  <body name="weld"><geom name="weld_geom"/></body>
                  <body name="child" pos=".05 0 0"><joint type="hinge"/><geom name="child_geom"/>
                    <body name="child_weld"><geom name="child_weld_geom"/></body>
                  </body>
                </body>
              </worldbody></mujoco>"""
        )
        return path

    def test_parent_filter_authors_adjacent_weld_groups_only(self):
        for disabled in (False, True):
            with self.subTest(filterparent_disabled=disabled):
                path = self.make_weld_groups(disabled)
                asset = mujoco_usd_converter.Converter().convert(path, tempfile.mkdtemp(prefix="converted-", dir=self.tmpDir()))
                stage = Usd.Stage.Open(asset.path)
                actual = {
                    (str(prim.GetPath()), str(target))
                    for prim in stage.Traverse()
                    if prim.HasAPI(UsdPhysics.FilteredPairsAPI)
                    for target in UsdPhysics.FilteredPairsAPI(prim).GetFilteredPairsRel().GetTargets()
                }
                root = "/weld_groups/Geometry/root"
                expected = (
                    {(root + first, root + second) for first in ("", "/weld") for second in ("/child", "/child/child_weld")}
                    if not disabled
                    else set()
                )
                self.assertEqual(actual, expected)

    def test_parent_filter_applies_to_weld_groups_not_world(self):
        for disabled in (False, True):
            with self.subTest(filterparent_disabled=disabled):
                path = self.make_weld_groups(disabled)
                expected = {
                    frozenset(("world_geom", name))
                    for name in ("root_geom", "weld_geom", "child_geom", "child_weld_geom")
                }
                if disabled:
                    expected.update(
                        frozenset((first, second))
                        for first in ("root_geom", "weld_geom")
                        for second in ("child_geom", "child_weld_geom")
                    )
                self.assert_native_contacts(path, expected)

    def make_world_pair(self):
        path = pathlib.Path(self.tmpDir()) / "world_pair.xml"
        path.write_text(
            """<mujoco model="world_pair">
              <default><geom type="sphere" size=".1" mass="1"/></default>
              <worldbody><geom name="world_geom"/>
                <body name="root" pos=".05 0 0"><freejoint/><geom name="allowed"/><geom name="blocked"/></body>
              </worldbody>
              <contact><exclude body1="world" body2="root"/><pair geom1="world_geom" geom2="allowed"/></contact>
            </mujoco>"""
        )
        return path

    def test_world_body_exclude_authors_only_other_geom_filters(self):
        self.assert_authored_geom_filters(self.make_world_pair(), (("world_geom", "blocked"),))

    def test_world_body_exclude_allows_explicit_geom_pair(self):
        path = self.make_world_pair()
        self.assert_native_contacts(path, {frozenset(("world_geom", "allowed"))}, pair_warning=True)

    def test_world_body_exclude_keeps_other_static_body_contacts(self):
        path = pathlib.Path(self.tmpDir()) / "world_exclude.xml"
        path.write_text(
            """<mujoco model="world_exclude">
              <default><geom type="sphere" size=".1" mass="1"/></default>
              <worldbody><geom name="world_geom"/>
                <body name="static"><geom name="static_geom"/></body>
                <body name="root" pos=".05 0 0"><freejoint/><geom name="root_geom"/></body>
              </worldbody>
              <contact><exclude body1="world" body2="root"/></contact>
            </mujoco>"""
        )
        self.assert_native_contacts(path, {frozenset(("static_geom", "root_geom"))})

    def make_equality_pair(self, kind):
        path = pathlib.Path(self.tmpDir()) / f"{kind}_release.xml"
        anchor = ' anchor="0 0 0"' if kind == "connect" else ""
        path.write_text(
            f"""<mujoco model="{kind}_release">
              <default><geom type="sphere" size=".1" mass="1"/></default>
              <worldbody>
                <body name="a"><freejoint/><geom name="a_geom"/></body>
                <body name="b" pos=".05 0 0"><freejoint/><geom name="b_geom"/></body>
              </worldbody>
              <equality><{kind} name="attachment" body1="a" body2="b"{anchor}/></equality>
            </mujoco>"""
        )
        return path

    def test_equality_joint_does_not_filter_active_or_released_contacts(self):
        for kind in ("weld", "connect"):
            with self.subTest(equality=kind):
                path = self.make_equality_pair(kind)
                model = mujoco.MjModel.from_xml_path(str(path))
                data = mujoco.MjData(model)
                asset = mujoco_usd_converter.Converter().convert(path, tempfile.mkdtemp(prefix="converted-", dir=self.tmpDir()))
                stage = Usd.Stage.Open(asset.path)
                joint = stage.GetPrimAtPath(f"/{kind}_release/Physics/attachment")
                self.assertTrue(joint.HasAPI(f"MjcEquality{kind.capitalize()}API"))
                self.assertTrue(UsdPhysics.Joint(joint).GetCollisionEnabledAttr().Get())
                for active in (True, False):
                    data.eq_active[:] = active
                    mujoco.mj_forward(model, data)
                    contacts = {
                        frozenset((model.geom(c.geom1).name, model.geom(c.geom2).name)) for c in data.contact[: data.ncon]
                    }
                    self.assertEqual(contacts, {frozenset(("a_geom", "b_geom"))})

    def test_equality_keeps_contacts_when_active_and_released(self):
        for kind in ("weld", "connect"):
            with self.subTest(equality=kind):
                self.assert_native_contacts(self.make_equality_pair(kind), {frozenset(("a_geom", "b_geom"))}, release=True)
