# Force-driven arms with bilateral palm support

A hand can appear to touch a sleeve in a camera view while the wearer supports all of its own weight. To establish a physical support interaction, measure both the contact force and the change in motion when the contact is removed.

Use a source with identifiable shoulder, elbow, wrist and palm frames. Record the coordinate convention and the direction of gravity. Attach collision proxies to the physical arms and tune torque-limited, compliant tracking in joint coordinates. Keep the pose targets separate from the solver states. Pose the visible actors from the solver output.

Check the approach as well as the hold. A hand may finish in a convincing position after a forearm has swept through the other character's torso and pushed against it. Compare upper-arm paths by anatomical contact pair. Preserve the failed approach for regression. For the support test, disable only the two intended inter-person palm contacts, repeat the solve from the same initial conditions and compare the signed upward load and supported wrist height. A large load on the wrong body, a strong tracking servo masking the support, or a persistent solver gap each call for a different repair.

This procedure addresses standing upper-body performances with fixed stance support. A moving deck, free balance, finger grasping and cloth dynamics need their own models and native checks. The film geometry and reference pose sequence determine the test case. Masses, gains and tolerances must be estimated and tested again when transferred to a different cast.
