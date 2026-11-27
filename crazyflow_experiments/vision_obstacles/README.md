# Vision obstacles

The vision reach task of `vision/` with upright poles in the lab splat. Every world draws its own
layout of `ObstacleParams.n_obstacles` poles at the start of an episode, clear of the start and the
goal, and touching a pole ends the episode like leaving the flyable space. The poles are rendered
into the camera frames, so the policy sees them, while their positions stay in the environment state
as privileged information for an expert or a safety filter.

```bash
pixi run -e vision python crazyflow_experiments/vision_obstacles/view.py --n_obstacles 4
```

flies the expert of `vision/expert.py`, which knows nothing of the poles yet, in the browser viewer
and shows the onboard camera. The environment needs the lab splat, see `vision/README.md`.

## Obstacles

The poles are the cylinders of the safe reach environment with their own size, 5 cm radius and
2.5 m height by default, above the ceiling of the flyable space, so the drone cannot pass over them.
`obstacles.py` holds their parameters, the layout and the distance to them:

- **Layout.** Every pole draws `candidates` places in the field and takes the first one whose
  surface keeps `free_radius` from start and goal. With the defaults a pole finds no clear place
  with a chance of about 3e-8 and then keeps its first place.
- **Collision.** `cylinder_sdf` is the exact signed distance to the capped cylinder, and the drone
  touches a pole when the distance from its center falls below its collision radius. The same
  function can serve as the barrier of a safety filter.
- **Rendering.** `pole_gaussians` covers the cylinder surface with opaque spherical gaussians in
  green (#7AB51D) and white bands. The gaussians of one pole are built once in the pole frame;
  `env.build_render_fn` appends one block per pole to the scene and moves block k onto pole k of
  each world with `splax.render`'s `gaussian_transforms`, so the poles cost memory once and a
  transform per pole and world.

## Code

`env.py` is `core/envs/vision_reach_env.py` with the obstacles added: the class derives from
`VisionReachEnv` for its constants, which the expert reads, and `create` is a copy with the obstacle
layout, the collision and the pole rendering added. Everything else is imported unchanged from
`vision/` and `core/`.
