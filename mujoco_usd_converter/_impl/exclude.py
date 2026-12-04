# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import mujoco
from pxr import Sdf, Tf, Usd, UsdPhysics

from .data import ConversionData, Tokens

__all__ = ["convert_excludes"]


def convert_excludes(data: ConversionData):
    body_pairs: dict[tuple[Sdf.Path, Sdf.Path], tuple[Usd.Prim, Usd.Prim]] = {}
    explicit: dict[Sdf.Path, set[Sdf.Path]] = {}
    for pair in data.spec.pairs:
        first, second = data.geom_targets.get(pair.geomname1), data.geom_targets.get(pair.geomname2)
        if first is None or second is None:
            Tf.Warn(f"Geom '{pair.geomname1}' or '{pair.geomname2}' not found for explicit contact pair")
            continue
        explicit.setdefault(first, set()).add(second)
        explicit.setdefault(second, set()).add(first)

    def body_target(name: str) -> Usd.Prim | None:
        if name == data.spec.worldbody.name:
            return data.content[Tokens.Physics].GetDefaultPrim().GetChild(Tokens.Geometry)
        return data.references[Tokens.PhysicsBodies].get(name)

    for exclude in data.spec.excludes:
        body1, body2 = body_target(exclude.bodyname1), body_target(exclude.bodyname2)
        if not body1 or not body2:
            Tf.Warn(f"Body '{exclude.bodyname1}' or '{exclude.bodyname2}' not found for contact exclude")
            continue
        if body1 == body2:
            Tf.Warn(f"Contact exclude cannot refer to the same body '{exclude.bodyname1}'")
            continue
        body_pairs[tuple(sorted((body1.GetPath(), body2.GetPath())))] = (body1, body2)

    if not (data.spec.option.disableflags & int(mujoco.mjtDisableBit.mjDSBL_FILTERPARENT)):
        # MuJoCo applies the parent rule to weld groups, not just directly
        # connected bodies. The world weld group is exempt from this rule.
        welds: dict[mujoco.MjsBody, mujoco.MjsBody | None] = {}
        members: dict[mujoco.MjsBody, list[Usd.Prim]] = {}
        parents: dict[mujoco.MjsBody, mujoco.MjsBody] = {}
        for body, prim in data.body_targets.items():
            parent_weld = welds.get(body.parent)
            weld = body if body.joints or body.mocap else parent_weld
            welds[body] = weld
            if weld is None:
                continue
            members.setdefault(weld, []).append(prim)
            if weld is body and parent_weld is not None:
                parents[weld] = parent_weld
        for child_weld, parent_weld in parents.items():
            for parent in members[parent_weld]:
                for child in members[child_weld]:
                    body_pairs[tuple(sorted((parent.GetPath(), child.GetPath())))] = (parent, child)

    for body1, body2 in body_pairs.values():
        # Explicit geom pairs take precedence over body and parent excludes.
        # Expand only pairs with exceptions, and only their own colliders.
        # Physics content consists of overrides, so include undefined children.
        first_geoms = [child for child in body1.GetAllChildren() if child.HasAPI(UsdPhysics.CollisionAPI)]
        second_geoms = [child for child in body2.GetAllChildren() if child.HasAPI(UsdPhysics.CollisionAPI)]
        if not first_geoms or not second_geoms:
            continue
        has_exception = False
        if explicit:
            second_paths = {prim.GetPath() for prim in second_geoms}
            has_exception = any(not second_paths.isdisjoint(explicit.get(prim.GetPath(), ())) for prim in first_geoms)
        sources = first_geoms if has_exception or not body1.HasAPI(UsdPhysics.RigidBodyAPI) else (body1,)
        targets = second_geoms if has_exception or not body2.HasAPI(UsdPhysics.RigidBodyAPI) else (body2,)
        for source in sources:
            permitted = explicit.get(source.GetPath(), ())
            for target in targets:
                if target.GetPath() not in permitted:
                    filtered_pairs_api = UsdPhysics.FilteredPairsAPI.Apply(source)
                    filtered_pairs_api.GetFilteredPairsRel().AddTarget(target.GetPath())

