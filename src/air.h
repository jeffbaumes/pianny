/* air.h - 3D linear acoustics in air by finite differences (staggered pressure/velocity "Yee" grid, leapfrog in time).
 *
 *   d v / d t = -(1/rho) grad p            (velocity on cell faces)
 *   d p / d t = -rho c^2 div v             (pressure at cell centres)
 *
 * Geometry is voxelised: every cell is air (0), a solid wall of some admittance (1..253), or a driven board cell (254) whose
 * vertical faces move with a prescribed velocity.  Faces between air and a wall are rigid (v = 0) or, for a wall of normalised
 * admittance beta > 0, obey the locally reacting condition  p_face = (rho c / beta) v_n  (a half-cell impedance update, passive
 * for every beta >= 0).  Open faces are closed by convolutional perfectly matched layers (CFS-CPML, memory variables kept in
 * the layer only), so a source in the middle of the grid radiates into free space.  The solver is exact for the continuous
 * equations to second order; numerical dispersion (about (kdx)^2/24 axial, zero on the diagonal at the stability limit) sets the
 * useful bandwidth, roughly 8 cells per wavelength.
 *
 * Cell (i,j,k), 1 <= i <= nx etc., is centred at ((i-0.5) dx, (j-0.5) dx, (k-0.5) dx) from the grid's lower corner.
 */
#ifndef AIR_H
#define AIR_H
#include <stddef.h>
#include <stdint.h>

typedef struct Air Air;

typedef struct {
    int nx, ny, nz;          /* interior cells */
    double dx, dt;           /* grid spacing (m), time step (s); needs c dt / dx <= 1/sqrt(3) */
    double rho, c;           /* kg/m^3, m/s */
    int npml;                /* absorbing layer thickness, cells */
    int pml[6];              /* which faces absorb: -x +x -y +y -z +z (1 = absorbing, 0 = rigid wall) */
    int nthreads;            /* worker threads (1 = none) */
    double sigma_scale;      /* multiplier on the optimal PML conductivity (1.0) */
    double alpha_hz;         /* CFS frequency shift of the layer (helps low frequencies / grazing waves) */
} AirConfig;

void air_config_default(AirConfig *cfg);       /* rho 1.2, c 343, npml 8, all faces absorbing, 1 thread */
Air *air_create(const AirConfig *cfg);
void air_destroy(Air *A);

/* geometry (before air_finalize) */
size_t air_index(const Air *A, int i, int j, int k);
void air_set_cell(Air *A, int i, int j, int k, int material);
int  air_get_cell(const Air *A, int i, int j, int k);
void air_set_beta(Air *A, int material, double beta);   /* wall admittance of material 1..253; 0 = rigid */
/* build the boundary lists; returns the number of driven board columns */
int  air_finalize(Air *A);
/* column c of the driven board: the cell (i,j,k) that moves; valid after air_finalize */
void air_column(const Air *A, int c, int *i, int *j, int *k);

/* one time step.  vz[c] = upward velocity (m/s) of driven column c during the step (may be NULL when there are none) */
void air_step(Air *A, const float *vz);
/* point volume source (m^3/s) in a cell for the next step (call before air_step) */
void air_inject(Air *A, int i, int j, int k, double volume_velocity);

/* microphones: physical position (m) from the grid's lower corner; trilinear interpolation of the cell-centred pressure */
int  air_probe_add(Air *A, double x, double y, double z);
double air_probe(const Air *A, int id);
/* a point volume source (m^3/s) spread over a probe's 8 cells with its interpolation weights: the transpose of reading the probe,
   so that by reciprocity the field it makes, read anywhere, is the response of the probe to a source there */
void air_probe_inject(Air *A, int id, double volume_velocity);
float air_pressure(const Air *A, int i, int j, int k);
void air_reset(Air *A);
uint64_t air_hash(const Air *A, uint64_t seed);  /* fingerprint of the configuration, geometry and probes (for caching responses) */                         /* fields, absorbing-layer memory and wall states back to rest */
/* net force on every driven column (N, upward): (p_below - p_above) * dx^2, for the optional two-way coupling */
void air_column_force(const Air *A, float *f);

double air_pmax(const Air *A);                  /* max |p| over the grid (diagnostic) */
double air_cells(const Air *A);                 /* number of cells */
long air_steps(const Air *A);
#endif
