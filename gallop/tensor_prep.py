# coding: utf-8
# Copyright (c) Mark Spillman.
# Distributed under the terms of the GPL v3 License.
"""
Provides functions to generate all of the tensors needed for local optimisation
"""

from typing import Any
import logging
import os

import torch
import numpy as np

logger = logging.getLogger(__name__)


def get_zm_related_tensors(Structure: Any, n_samples: int, dtype: torch.dtype, device: Any) -> dict[str, Any]:
    """
    Get tensors about the ZMs from the numpy arrays in the Structure.

    The external and internal DoF tensors may contain information
    pertaining to multiple fragments. The information needs to be indexed
    such that positions, rotations and torsions are assigned consistently
    and correctly. Example below has 2 fragments, with 6 torsions each.
    Each fragment therefore requires:
        3 x position, 4 x quaternions, 6 x torsions
    The layout of the DoF of the tensors is as follows:
        external = n_samples*[pos_1_x, pos_1_y, pos_1_z, pos_2_x, pos_2_y,
                                pos_2_z, rot_1_q1, rot_1_q2, rot_1_q3, rot_1_q4,
                                rot_2_q1, rot_2_q2, rot_2_q3, rot_2_q4]
        internal = n_samples*[tor_1_1, tor_1_2, tor_1_3, tor_1_4, tor_1_5,
                                tor_1_6, tor_2_1, tor_2_2, tor_2_3, tor_2_4,
                                tor_2_5, tor_2_6]
    This function makes lists of numpy arrays: position_indices,
    rotation_indices, torsion_indices that denote what information
    pertains to each fragment. In the above example:
        position_indices = [[0,1,2], [3,4,5]]
        rotation_indices = [[6,7,8,9], [10,11,12,13]]
        torsion_indices  = [[0,1,2,3,4,5], [6,7,8,9,10,11]]

    Args:
        Structure (class): GALLOP structure object
        n_samples (int): Number of simultaneous samples to load
        dtype (torch dtype): dtype to use for tensors
        device (torch device): device to move tensors to

    Returns:
        dict: Dictionary of the tensors. The complete dict of values returned
        by this function is given below:
            tensors = {"zmatrices_degrees_of_freedom" : zm_degrees_of_freedom,
                    "position" : zm_position_indices,
                    "rotation" : zm_rotation_indices,
                    "torsion" : zm_torsion_indices,
                    "initial_D2" : init_D2,
                    "torsion_refinable_indices" : torsion_refinable_indices,
                    "bond_connection" : bond_connection,
                    "angle_connection" : angle_connection,
                    "torsion_connection" : torsion_connection,
                    "init_cart_coords" : init_cart_coords,
                    "nsamples_ones" : nsamples_ones
                    }
    """
    position_indices = []
    rotation_indices = []
    torsion_indices = []
    zm_degrees_of_freedom = []
    init_D2 = []
    torsion_refinable_indices = []
    bond_connection = []
    angle_connection = []
    torsion_connection = []
    init_cart_coords = []
    n_atoms_asymmetric = 0
    i = 0
    # First loop over each of the z-matrices and get information about
    # connectivity, degrees of freedom etc
    for i, zm in enumerate(Structure.zmatrices):
        # First generate the indices needed
        if i == 0:
            position_indices.append(np.arange(zm.position_degrees_of_freedom))
            rotation_indices.append(np.arange(zm.rotation_degrees_of_freedom))
            torsion_indices.append(np.arange(zm.internal_degrees_of_freedom))
        else:
            try:
                max_pos = np.hstack(position_indices).max()
            except ValueError:
                max_pos = -1
            try:
                max_rot = np.hstack(rotation_indices).max()
            except ValueError:
                max_rot = -1
            try:
                max_tor = np.hstack(torsion_indices).max()
            except ValueError:
                max_tor = -1
            position_indices.append(np.arange(zm.position_degrees_of_freedom)
                                            + max_pos + 1)
            rotation_indices.append(np.arange(zm.rotation_degrees_of_freedom)
                                            + max_rot + 1)
            torsion_indices.append(np.arange(zm.internal_degrees_of_freedom)
                                            + max_tor + 1)
        zm_degrees_of_freedom.append(zm.degrees_of_freedom)

        # Now get initial D2 matrix and torsion refinable indices for
        # internal -> Cartesian conversion
        # and get initial Cartesian coordinates for rigid bodies. See (S)NeRF
        # paper and gallop.z_matrix for more details.
        if Structure.ignore_H_atoms:
            init_D2_stacked = zm.initial_D2_no_H.reshape(1,
                        zm.initial_D2_no_H.shape[0],
                        zm.initial_D2_no_H.shape[1]).repeat(n_samples,axis=0)
            torsion_refinable_indices.append(torch.from_numpy(
                zm.torsion_refinable_indices_no_H).type(torch.long).to(device))
            if zm.degrees_of_freedom == 7:
                init_cart_coords.append(torch.from_numpy(
                        zm.initial_cartesian_no_H.reshape(1,
                        zm.initial_cartesian_no_H.shape[0],
                        zm.initial_cartesian_no_H.shape[1])
                        .repeat(n_samples,axis=0)).type(dtype).to(device))
            else:
                init_cart_coords.append([])
        else:
            init_D2_stacked = zm.initial_D2.reshape(1,
                                zm.initial_D2.shape[0],
                                zm.initial_D2.shape[1]).repeat(n_samples,axis=0)
            torsion_refinable_indices.append(
                torch.from_numpy(
                    zm.torsion_refinable_indices).type(torch.long).to(device)
                )
            if zm.degrees_of_freedom == 7:
                init_cart_coords.append(torch.from_numpy(
                        zm.initial_cartesian.reshape(1,
                            zm.initial_cartesian.shape[0],
                            zm.initial_cartesian.shape[1]).repeat(
                                n_samples,axis=0)).type(dtype).to(device)
                                )
            else:
                init_cart_coords.append([])

        init_D2.append(torch.from_numpy(init_D2_stacked).type(dtype).to(device))

        # Next get the molecular connectivity information
        if Structure.ignore_H_atoms:
            bond_connection.append(
                torch.from_numpy(
                    zm.bond_connection_no_H).type(torch.long).to(device)
                )
            angle_connection.append(
                torch.from_numpy(
                    zm.angle_connection_no_H).type(torch.long).to(device)
                )
            torsion_connection.append(
                torch.from_numpy(
                    zm.torsion_connection_no_H).type(torch.long).to(device)
                )
        else:
            bond_connection.append(
                torch.from_numpy(zm.bond_connection).type(torch.long).to(device)
                )
            angle_connection.append(
                torch.from_numpy(
                    zm.angle_connection).type(torch.long).to(device)
                )
            torsion_connection.append(
                torch.from_numpy(
                    zm.torsion_connection).type(torch.long).to(device)
                )
        if Structure.ignore_H_atoms:
            n_atoms_asymmetric += zm.coords_no_H.shape[0]
        else:
            n_atoms_asymmetric += zm.coords.shape[0]

    # Now correct the external DoF indices for rotations
    # The external input has the following layout:
    # pos_zm_1, pos_zm_2, ... , pos_zm_n, rot_zm_1, rot_zm_2, ... , rot_zm_n
    # so the previously generated indices need to be corrected for the total
    # number of positional indexes that are also included.
    for r in rotation_indices:
        try:
            r+=np.hstack(position_indices).max()+1
        except ValueError:
            pass

    # Add this information to the Structure object for easy access
    Structure.degrees_of_freedom = zm_degrees_of_freedom
    Structure.position_indices   = position_indices
    Structure.rotation_indices   = rotation_indices
    Structure.torsion_indices    = torsion_indices

    # Create the lists of PyTorch tensors needed. Tensors used for indexing must
    # be of type torch.long
    zm_position_indices = []
    zm_rotation_indices = []
    zm_torsion_indices  = []
    for p in position_indices:
        zm_position_indices.append(
                                torch.from_numpy(p).type(torch.long).to(device))
    for r in rotation_indices:
        zm_rotation_indices.append(
                                torch.from_numpy(r).type(torch.long).to(device))
    for t in torsion_indices:
        zm_torsion_indices.append(
                                torch.from_numpy(t).type(torch.long).to(device))

    # nsamples_ones needed for fall-back Structure factor calculation method.
    # It is concatenated with the x,y,z fractional coordinates, which then
    # allows for multiplication with the affine matrices to generate symmetry
    # equivalent positions.
    nsamples_ones = torch.ones(n_samples,
                                n_atoms_asymmetric,
                                1).type(dtype).to(device)

    tensors = {"zmatrices_degrees_of_freedom" : zm_degrees_of_freedom,
                "position" : zm_position_indices,
                "rotation" : zm_rotation_indices,
                "torsion" : zm_torsion_indices,
                "initial_D2" : init_D2,
                "torsion_refinable_indices" : torsion_refinable_indices,
                "bond_connection" : bond_connection,
                "angle_connection" : angle_connection,
                "torsion_connection" : torsion_connection,
                "init_cart_coords" : init_cart_coords,
                "nsamples_ones" : nsamples_ones}

    return tensors

def get_dw_factors(Structure: Any) -> dict[str, float]:
    """
    Get the Debye-Waller factors for inclusion in the intensity calculations

    Args:
        Structure (class): GALLOP structure object

    Returns:
        dict: Debye-Waller factors for each atom in a ZM.
    """
    dw_factors = {}
    for zm in Structure.zmatrices:
        dw_factors.update(zm.dw_factors)
    return dw_factors

def get_data_related_tensors(Structure: Any, n_reflections: int | None, dtype: torch.dtype, device: Any,
    verbose: bool=True) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Get tensors about the PXRD data from the numpy arrays in the Structure

    Args:
        Structure (Structure): GALLOP structure object.
        n_reflections (int or None): Number of reflections to include in the
            chi-squared calculation; None uses all available reflections.
        dtype (torch.dtype): Data type for the returned tensors.
        device (torch.device): Device to place the tensors on.
        verbose (bool, optional): Print progress information. Defaults to True.

    Returns:
        dict: Dictionary of the tensors
    """
    if n_reflections is not None:
        assert n_reflections > 0, "Cannot optimise with <= 0 reflections"
        if n_reflections >  len(Structure.hkl):
            n_reflections = len(Structure.hkl)
    else:
        n_reflections = len(Structure.hkl)
    if verbose:
        total_ref = len(Structure.hkl)
        try:
            res = Structure.get_resolution(Structure.twotheta[n_reflections-1],)
        except IndexError:
            try:
                res = Structure.dspacing[n_reflections-1]
            except IndexError:
                logger.warning("List index out of range!")

        logger.info("Using %s of %s available reflections.", n_reflections, total_ref)
        logger.info("Resolution with %s reflections: %s", n_reflections, res)

    intensity_tensors = {}
    chi2_tensors = {}
    intensity_tensors["affine_matrices"] = torch.from_numpy(
                        Structure.affine_matrices).type(dtype).to(device)
    intensity_tensors["hkl"] = torch.from_numpy(
                        Structure.hkl[:n_reflections].T).type(dtype).to(device)
    intensity_tensors["lattice_inv_matrix"] = torch.from_numpy(
                np.copy(Structure.lattice.inv_matrix)).type(dtype).to(device)


    inverse_covariance_matrix = Structure.inverse_covariance_matrix
    inverse_covariance_matrix = inverse_covariance_matrix[:n_reflections,
                                                            :n_reflections]
    chi2_tensors["inverse_covariance_matrix"] = torch.from_numpy(
                            inverse_covariance_matrix).type(dtype).to(device)
    chi2_tensors["observed_intensities"] = torch.from_numpy(
                Structure.intensities[:n_reflections]).type(dtype).to(device)
    chi2_tensors["chisqd_scale_sum_1_1"] = torch.mv(
                                chi2_tensors["inverse_covariance_matrix"],
                                chi2_tensors["observed_intensities"])
    return intensity_tensors, chi2_tensors

def get_all_required_tensors(Structure: Any, external: Any=None, internal: Any=None,
    n_samples: int = 10000, device: Any = None, dtype: torch.dtype | None = None, n_reflections: int | None = None, verbose: bool = False,
    include_dw_factors: bool=True, requires_grad: bool=True, from_CIF: bool=False) -> dict[str, Any]:
    """
    Gather all of the information needed to run calculations on the GPU. This
    will differ depending on if the input is a set of external/internal degrees
    of freedom (standard) or if the input is directly from a CIF (used for
    mostly for debugging and comparison to DASH-derived values)

    Args:
        Structure (Structure Class): Class containing all of the data and
            z-matrices
        external (Numpy array, optional): Either a numpy array of the external
            DoF or None.
            If None, then the external DoF will be generated randomly.
            Defaults to None.
        internal (Numpy array, optional): Either a numpy array of the internal
            DoF or None.
            If None, then the external DoF will be generated randomly.
            Defaults to None.
        n_samples (int, optional): If external is None, sets how many samples
            of external DoF to take. Defaults to 10000.
        device (torch device, optional): Where to run the code. If None, will
            check for a GPU and run on that if one is available.
        n_reflections (int, optional): Number of reflections to consider in
            chi^2 calculations. If None, will use all available.
        verbose (bool, optional): Print out some information or not. Defaults
            to False.
        include_dw_factors (bool, optional): Include Debye-Waller factors in
            the intensity calculations. Defaults to True.
        requires_grad (bool, optional): Gradients are required if parameters
            (external, internal) need to be optimised. Defaults to True.
        from_CIF (bool, optional): If reading coordinates from a CIF, need to
            change which tensors are required. Defaults to False.

    Returns:
        dict: A dictionary of the required Tensors
    """
    assert len(Structure.zmatrices) > 0 or from_CIF, "No Z-matrices have been added!"

    if Structure.total_external_degrees_of_freedom is None:
        Structure.get_total_degrees_of_freedom()

    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if dtype is None:
        dtype = torch.float32

    if external is None:
        pos = torch.rand(
                    (n_samples, Structure.total_position_degrees_of_freedom))
        rot = torch.rand(
                    (n_samples, Structure.total_rotation_degrees_of_freedom))
        rot -= 0.5
        rot *= 2
        external = torch.cat([pos, rot], dim=1)
        external = external.type(dtype).to(device)
        if requires_grad:
            external.requires_grad = True
    else:
        n_samples = external.shape[0]
        try:
            external = torch.from_numpy(external).type(dtype).to(device)
            if requires_grad:
                external.requires_grad = True
        except TypeError:
            logger.error("Can't convert input %s to pytorch tensor", external)

    if internal is None:
        tor = torch.rand((n_samples,
                        Structure.total_internal_degrees_of_freedom))
        tor -= 0.5
        tor *= 2*np.pi
        internal = tor.type(dtype).to(device)
        if requires_grad:
            internal.requires_grad = True
    else:
        error = "external.shape[0] != internal.shape[0]"
        assert n_samples == internal.shape[0], error
        try:
            internal = torch.from_numpy(internal).type(dtype).to(device)
            if requires_grad:
                internal.requires_grad = True
        except TypeError:
            logger.error("Can't convert input %s to pytorch tensor", internal)

    if include_dw_factors:
        if from_CIF:
            dw_factors = Structure.CIF_dw_factors
        else:
            dw_factors = get_dw_factors(Structure)
    else:
        dw_factors = {}

    intensity_tensors, chi2_tensors = get_data_related_tensors(Structure,
                                n_reflections, dtype, device, verbose=verbose)

    if from_CIF:
        if Structure.ignore_H_atoms:
            n_atoms_asymmetric = Structure.cif_frac_coords_no_H.shape[0]
            asymmetric_frac_coords = Structure.cif_frac_coords_no_H.reshape(1,
                                                        n_atoms_asymmetric,3)
        else:
            n_atoms_asymmetric = Structure.cif_frac_coords.shape[0]
            asymmetric_frac_coords = Structure.cif_frac_coords.reshape(1,
                                                        n_atoms_asymmetric,3)
        asymmetric_frac_coords = torch.from_numpy(asymmetric_frac_coords)
        asymmetric_frac_coords = asymmetric_frac_coords.type(dtype).to(device)
        nsamples_ones = torch.ones(n_samples,
                                n_atoms_asymmetric,
                                1).type(dtype).to(device)
        intensity_tensors["asymmetric_frac_coords"] = asymmetric_frac_coords
        intensity_tensors["nsamples_ones"] = nsamples_ones
    else:
        zm_tensors = {"external" : external, "internal" : internal,
                **get_zm_related_tensors(Structure, n_samples, dtype, device)}
    # Calculate terms that are used in the intensity calculations, which include
    # the atomic scattering factors etc.
    full_prefix = Structure.generate_intensity_calculation_prefix(
                        debye_waller_factors=dw_factors, just_asymmetric=False,
                        from_cif=from_CIF)[:n_reflections]
    asymm_prefix = Structure.generate_intensity_calculation_prefix(
                        debye_waller_factors=dw_factors, just_asymmetric=True,
                        from_cif=from_CIF)[:n_reflections]

    intensity_tensors["intensity_calc_prefix_fs"] = torch.from_numpy(
                                            full_prefix).type(dtype).to(device)
    intensity_tensors["intensity_calc_prefix_fs_asymmetric"] = torch.from_numpy(
                                            asymm_prefix).type(dtype).to(device)
    intensity_tensors["centrosymmetric"] = Structure.centrosymmetric
    intensity_tensors["space_group_number"] = Structure.sg_number

    tensors = {}
    if not from_CIF:
        zm_tensors["lattice_inv_matrix"] = intensity_tensors.pop(
                                                        "lattice_inv_matrix")
        intensity_tensors["nsamples_ones"] = zm_tensors.pop("nsamples_ones")
        tensors["zm"] = zm_tensors
    else:
        del intensity_tensors["lattice_inv_matrix"]

    tensors["int_tensors"] = intensity_tensors
    tensors["chisqd_tensors"] = chi2_tensors
    return tensors

def get_PO_tensors(Structure: Any, PO_axis: tuple[int, int, int], n_reflections: int | None, n_samples: int, device: Any, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Pre-calculate terms needed for preferred orientation correction. Adapted
    from the GSAS-II source code.

    Original code can be found in:
    GSASIIstrMath.py > GetPrefOri

    For original source code, see here:
        https://subversion.xray.aps.anl.gov/pyGSAS/trunk/GSASIIstrMath.py

    Args:
        Structure (GALLOP Structure): GALLOP Structure object
        PO_axis (list): List of Miller indices for the axis to apply PO
            correction to.
        n_reflections (int): Number of reflections to consider for chi2 calcs
        n_samples (int): Number of independent samples to optimise
        device (torch.device): Device to run calculations on
        dtype (torch.dtype): Data type to use for calculations

    Returns:
        Tuple of tensors: cosP, sinP (same meaning as used in GSAS code, but
            Tensors so applied for all reflections). Factor = refinable
            parameter, initialized to 1.0.
    """
    if n_reflections is not None:
        assert n_reflections > 0, "Cannot optimise with <= 0 reflections"
        if n_reflections >  len(Structure.hkl):
            n_reflections = len(Structure.hkl)
    else:
        n_reflections = len(Structure.hkl)
    PO_axis = np.array(PO_axis)
    hkl = Structure.hkl[:n_reflections]
    u = hkl / np.sqrt(np.einsum("kj,kj->k", hkl, np.einsum("ij,kj->ki",
                Structure.lattice.reciprocal_lattice.metric_tensor,hkl))).reshape(-1,1)
    cosP = np.einsum("ij,j->i", u, np.inner(
                    Structure.lattice.reciprocal_lattice.metric_tensor, PO_axis))
    one_minus_cosPsqd = 1.0-cosP**2
    one_minus_cosPsqd[one_minus_cosPsqd < 0.] *= 0.
    sinP = np.sqrt(one_minus_cosPsqd)
    cosP = torch.from_numpy(cosP).type(dtype).to(device)
    sinP = torch.from_numpy(sinP).type(dtype).to(device)
    factor = torch.from_numpy(np.ones(n_samples).reshape(-1,1)
                                ).type(dtype).to(device)
    factor.requires_grad = True

    return cosP, sinP, factor


def get_restraint_tensors(Structure: Any, dtype: torch.dtype, device: Any) -> dict[str, Any]:
    """Build tensors for active distance, angle and torsion restraints."""
    if Structure.ignore_H_atoms:
        distance_restraints = np.array(Structure.distance_restraints_no_H)
        angle_restraints = np.array(Structure.angle_restraints_no_H)
        torsion_restraints = np.array(Structure.torsion_restraints_no_H)
    else:
        distance_restraints = np.array(Structure.distance_restraints)
        angle_restraints = np.array(Structure.angle_restraints)
        torsion_restraints = np.array(Structure.torsion_restraints)

    lattice_matrix = torch.from_numpy(np.copy(
                            Structure.lattice.matrix)).type(dtype).to(device)

    if len(distance_restraints) != 0:
        restrain_d = True
        d_atoms = distance_restraints[:,:2]
        distances = distance_restraints[:,2]
        d_weights = distance_restraints[:,3]

    else:
        restrain_d = False
        d_atoms = np.array([])
        distances = np.array([])
        d_weights = np.array([])

    d_atoms = torch.from_numpy(d_atoms).type(torch.long).to(device)
    distances = torch.from_numpy(distances).type(dtype).to(device)
    d_weights = torch.from_numpy(d_weights).type(dtype).to(device)

    if len(angle_restraints) != 0:
        restrain_a = True
        a_atoms   = angle_restraints[:,:4]
        cos_angles = np.cos(np.deg2rad(angle_restraints[:,4]))
        a_weights = angle_restraints[:,5]

    else:
        restrain_a = False
        a_atoms = np.array([])
        cos_angles = np.array([])
        a_weights = np.array([])

    a_atoms = torch.from_numpy(a_atoms).type(torch.long).to(device)
    cos_angles = torch.from_numpy(cos_angles).type(dtype).to(device)
    a_weights = torch.from_numpy(a_weights).type(dtype).to(device)

    if len(torsion_restraints) != 0:
        restrain_t = True
        t_atoms   = torsion_restraints[:,:4]
        costorsions = np.cos(np.deg2rad(torsion_restraints[:,4]))
        sintorsions = np.sin(np.deg2rad(torsion_restraints[:,4]))
        t_weights = torsion_restraints[:,5]

    else:
        restrain_t = False
        t_atoms = np.array([])
        costorsions = np.array([])
        sintorsions = np.array([])
        t_weights = np.array([])

    t_atoms = torch.from_numpy(t_atoms).type(torch.long).to(device)
    costorsions = torch.from_numpy(costorsions).type(dtype).to(device)
    sintorsions = torch.from_numpy(sintorsions).type(dtype).to(device)
    t_weights = torch.from_numpy(t_weights).type(dtype).to(device)

    restraints = {}
    restraints["lattice_matrix"] = lattice_matrix
    restraints["d_atoms"] = d_atoms
    restraints["distances"] = distances
    restraints["d_weights"] = d_weights
    restraints["a_atoms"] = a_atoms
    restraints["cos_angles"] = cos_angles
    restraints["a_weights"] = a_weights
    restraints["t_atoms"] = t_atoms
    restraints["sintorsions"] = sintorsions
    restraints["costorsions"] = costorsions
    restraints["t_weights"] = t_weights
    restraints["restrain_d"] = restrain_d
    restraints["restrain_a"] = restrain_a
    restraints["restrain_t"] = restrain_t

    return restraints


_PROFILE_TENSOR_CACHE_MAX = 4


def get_profile_tensors(Structure: Any, step: int, dtype: torch.dtype, device: Any) -> dict[str, Any]:
    """Build or retrieve cached tensors and algebraic constants for profile chi-squared."""
    # Get the Torch tensors we'll need for calculating the profile chisquared.
    # The identity constants M,b,c,D are the expensive part O(n_refl^2*n_pts) in
    # float64 and are only built when the identity path is enabled, so
    # GALLOP_PROFILE_IDENTITY=0 avoids that cost when disabled.
    #
    # The cache lives on the Structure, is bounded (LRU, evicting the oldest
    # entry), and holds references to the source numpy arrays whose ids are in
    # the key: an id cannot be recycled while the entry exists, so a replaced
    # profile array can never produce a stale hit.
    identity = os.environ.get("GALLOP_PROFILE_IDENTITY", "1") != "0"
    profile_np = Structure.profile
    baseline_np = Structure.baseline_peaks
    contributing_np = Structure.n_contributing_peaks
    _key = (id(profile_np), id(baseline_np), id(contributing_np), int(step),
            str(dtype), str(device), bool(identity))
    _cache = getattr(Structure, "_profile_tensor_cache", None)
    if _cache is None:
        _cache = {}
        Structure._profile_tensor_cache = _cache
    if _key in _cache:
        _out, _p, _b, _c = _cache.pop(_key)
        _cache[_key] = (_out, _p, _b, _c)      # move to newest
        return _out
    subset = Structure.n_contributing_peaks > 0
    baseline_peaks = torch.from_numpy(
                            Structure.baseline_peaks[:,subset][:,::step]
                        ).type(dtype).to(device)
    profile = torch.from_numpy(
                    Structure.profile[subset][::step]
                ).type(dtype).to(device)
    scale_numerator = profile[:,1].sum()
    weights = profile[:,2]**(-2)

    out = {"baseline_peaks":baseline_peaks, "profile":profile,
           "scale_numerator":scale_numerator, "weights":weights,
           "n_points":profile.shape[0]}

    if identity:
        # Identity constants for the profile chi2 (see chi2.calc_prof_chisqd):
        #   P = I @ B, chi2 = sum(w (s P - obs)^2)/(n_pts-2), s = k/sum(P)
        # expands to   (s^2 A - 2 s C + D)/(n_pts-2)  with
        #   M = B diag(w) B^T, b = B 1, c = B (w*obs), D = obs^T diag(w) obs.
        # Accumulated in float64 once per dataset, then cast to the working dtype.
        B64 = baseline_peaks.to(torch.float64)
        w64 = weights.to(torch.float64)
        obs64 = profile[:, 1].to(torch.float64)
        out["M"] = (B64 @ (w64[:, None] * B64.T)).to(dtype)
        out["b"] = (B64 @ torch.ones(B64.shape[1], device=B64.device,
                                     dtype=torch.float64)).to(dtype)
        out["c"] = (B64 @ (w64 * obs64)).to(dtype)
        out["D"] = (w64 * obs64 * obs64).sum().to(dtype)

    while len(_cache) >= _PROFILE_TENSOR_CACHE_MAX:
        _cache.pop(next(iter(_cache)))
    _cache[_key] = (out, profile_np, baseline_np, contributing_np)
    return out
