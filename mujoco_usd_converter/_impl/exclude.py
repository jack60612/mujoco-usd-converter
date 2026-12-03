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

    for exclude in data.spec.excludes:
        if exclude.bodyname1 not in data.references[Tokens.PhysicsBodies] or exclude.bodyname2 not in data.references[Tokens.PhysicsBodies]:
            Tf.Warn(f"Body '{exclude.bodyname1}' or '{exclude.bodyname2}' not found for contact exclude")
            continue
        body1 = data.references[Tokens.PhysicsBodies][exclude.bodyname1].GetPrim()
        body2 = data.references[Tokens.PhysicsBodies][exclude.bodyname2].GetPrim()
        body_pairs[tuple(sorted((body1.GetPath(), body2.GetPath())))] = (body1, body2)

    # USD joint collisionEnabled is true so geom-specific exceptions survive.
    # Recreate MuJoCo's implicit parent filter unless it was disabled in MJCF.
    if not (data.spec.option.disableflags & int(mujoco.mjtDisableBit.mjDSBL_FILTERPARENT)):
        for body, child in data.body_targets.items():
            parent = data.body_targets.get(body.parent)
            if parent is not None and parent.HasAPI(UsdPhysics.RigidBodyAPI):
                body_pairs[tuple(sorted((parent.GetPath(), child.GetPath())))] = (parent, child)

    for body1, body2 in body_pairs.values():

        # An explicit MJCF geom pair takes precedence over a body exclusion.
        # Expand only exclusions with such exceptions, retaining compact
        # rigid-body filtering for every other pair.
        first_geoms = [child for child in body1.GetAllChildren() if child.HasAPI(UsdPhysics.CollisionAPI)]
        second_geoms = [child for child in body2.GetAllChildren() if child.HasAPI(UsdPhysics.CollisionAPI)]
        second_paths = {prim.GetPath() for prim in second_geoms}
        has_exception = any(explicit.get(prim.GetPath(), set()) & second_paths for prim in first_geoms)
        sources = first_geoms if has_exception else get_exclude_targets(body1)
        targets = second_geoms if has_exception else get_exclude_targets(body2)
        for source in sources:
            permitted = explicit.get(source.GetPath(), set())
            for target in targets:
                if target.GetPath() not in permitted:
                    filtered_pairs_api = UsdPhysics.FilteredPairsAPI.Apply(source)
                    filtered_pairs_api.GetFilteredPairsRel().AddTarget(target.GetPath())


def get_exclude_targets(body: Usd.Prim) -> list[Usd.Prim]:
    # Physics content consists of overrides, so include undefined children.
    colliders = [child for child in body.GetAllChildren() if child.HasAPI(UsdPhysics.CollisionAPI)]
    if not colliders:
        return []
    if body.HasAPI(UsdPhysics.RigidBodyAPI):
        return [body]
    return colliders
