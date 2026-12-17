"""Shared command line modes for the photo and Hypersim entry points."""


def parse_modes(parser, argv=None):
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--enhanced", action="store_true", help="v2 depth-derived normals only")
    modes.add_argument("--legacy", action="store_true", help="original single-pass geometry")
    modes.add_argument("--direct-normals", action="store_true", help="native-scale DSINE with flip")
    modes.add_argument("--multiscale-normals", action="store_true", help="two-scale DSINE with flip (default)")
    args = parser.parse_args(argv)
    geometry_only = getattr(args, "baseline", False) or getattr(args, "normals", None) is not None
    if geometry_only and (args.direct_normals or args.multiscale_normals):
        parser.error("--baseline and --normals cannot be used with DSINE modes")
    if not (args.legacy or args.enhanced or args.direct_normals or geometry_only):
        args.multiscale_normals = True
    args.direct_normals = args.direct_normals or args.multiscale_normals
    args.enhanced = not args.legacy
    args.normals = getattr(args, "normals", None) or "room"
    return args
