# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

from pxr import Sdf, Tf, Usd, UsdPhysics

from .data import ConversionData, Tokens

__all__ = ["convert_excludes"]


def convert_excludes(data: ConversionData):
    if not data.spec.excludes:
        return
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
