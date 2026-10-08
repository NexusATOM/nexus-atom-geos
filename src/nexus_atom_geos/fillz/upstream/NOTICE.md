# FV3 fillz source provenance

`fv_fill.F90` is the unmodified upstream file from GEOS-ESM/GFDL_atmos_cubed_sphere,
revision `019ce53fa646442ba026a3ebc3512709a6f04612`, path `model/fv_fill.F90`.
It retains its original LGPL-3.0-or-later notice. The accompanying license files
provide the LGPL and referenced GPL terms. See `provenance.json` for its hash.

The reference extractor copies the original `fillz` routine verbatim into a
standalone module; a separate wrapper supplies array I/O. The qualified branch
has `DEV_GFS_PHYS` undefined. This package does not change or push upstream source.
