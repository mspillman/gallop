"""
Z-matrix fragment representation and internal-coordinate helpers.
"""

import json
from typing import Any, cast

import numpy as np


def _d2_matrix(zm: np.ndarray) -> np.ndarray:
    """Return the NeRF D2 matrix for internal coordinates ``(r, theta, phi)``."""
    r = zm[:, 0]
    c_t = np.cos(zm[:, 1])
    s_t = np.sin(zm[:, 1])
    c_p = np.cos(zm[:, 2])
    s_p = np.sin(zm[:, 2])
    return cast(
        np.ndarray,
        r[:, None] * np.stack([-c_t, c_p * s_t, s_p * s_t], axis=1),
    )


#
# Things to add - extract occupancies from the ZM
#


class Fragment(object):
    """
    The GALLOP representation of Z-matrices.
    This has convenience methods for reading in DASH Z-matrices, as well as
    a very limited capability to read in gaussian formatted Z-matrices.
    Methods are included to strip out hydrogen atoms, as well as generate
    Cartesian coordinates.

    One common issue that is encountered is when refinable torsion angles are
    defined in terms of hydrogen atoms. This causes the method to remove the H
    atoms to fail.

    A simple fix for this is to:
        1. If not already available, generate a CIF of the structure from which
            the ZMs are being derived.
        2. Reorder the atoms in the CIF such that all non-H atoms come first.
        3. Regenerate the ZMs using makeZmatrix.exe (included with DASH)

    The new ZMs will no longer have H-atoms defining torsion angles and should
    not give any errors with this class.
    """

    filename: str
    elements: list[str]
    elements_no_H: list[str]
    coords: np.ndarray
    coords_no_H: np.ndarray
    coords_radians: np.ndarray
    coords_radians_no_H: np.ndarray
    bond_connection: np.ndarray
    angle_connection: np.ndarray
    torsion_connection: np.ndarray
    bond_connection_no_H: np.ndarray
    angle_connection_no_H: np.ndarray
    torsion_connection_no_H: np.ndarray
    bond_refinable: np.ndarray
    angle_refinable: np.ndarray
    torsion_refinable: np.ndarray
    bond_refinable_no_H: np.ndarray
    angle_refinable_no_H: np.ndarray
    torsion_refinable_no_H: np.ndarray
    bond_refinable_indices: np.ndarray
    angle_refinable_indices: np.ndarray
    torsion_refinable_indices: np.ndarray
    bond_refinable_indices_no_H: np.ndarray
    angle_refinable_indices_no_H: np.ndarray
    torsion_refinable_indices_no_H: np.ndarray
    dw_factors: dict[str, float]
    occus: np.ndarray
    occus_no_H: np.ndarray
    atom_names: list[str]
    atom_names_no_H: list[str]
    n_H_connected: np.ndarray
    initial_cartesian: np.ndarray
    initial_cartesian_no_H: np.ndarray
    initial_D2: np.ndarray
    initial_D2_no_H: np.ndarray
    H_atom_torsion_defs: bool
    degrees_of_freedom: int | np.integer[Any]
    external_degrees_of_freedom: int | np.integer[Any]
    position_degrees_of_freedom: int
    rotation_degrees_of_freedom: int
    internal_degrees_of_freedom: int | np.integer[Any]

    def __init__(self) -> None:
        """Create an empty fragment representation ready to be populated from IO."""
        self.filename = ""

    def __repr__(self) -> str:
        """Summarise filename, atom count, refinable torsions and degrees of freedom."""
        file_info = "Filename: " + self.filename
        n_non_H_atoms = "\nNon-H atoms: " + str(len(self.elements_no_H))
        n_ref_torsions = "\nrefinable torsions: " + str(np.sum(self.torsion_refinable))
        if self.degrees_of_freedom > 3:
            dof = (
                "\nDegrees of freedom: "
                + str(self.degrees_of_freedom)
                + " (7 + "
                + str(np.sum(self.torsion_refinable))
                + ")"
            )
        else:
            dof = "\nDegrees of freedom: " + str(self.degrees_of_freedom)

        return file_info + n_non_H_atoms + n_ref_torsions + dof

    def from_json(self, attributes: str | dict[str, Any], is_json: bool = True) -> None:
        """
        Load a fragment from its :meth:`to_json` representation.

        Args:
            attributes (str or dict): JSON string or dictionary of fragment
                attributes produced by :meth:`to_json`.
            is_json (bool, optional): Read JSON text when True, otherwise read
                the supplied dictionary directly. Defaults to True.
        """
        attributes_dict: dict[str, Any]
        if is_json:
            attributes_dict = json.loads(cast(str, attributes))
        else:
            attributes_dict = cast(dict[str, Any], attributes)
        for k, v in attributes_dict.items():
            if v[1]:
                setattr(self, k, np.array(v[0]))
            else:
                setattr(self, k, v[0])

    def to_json(self, return_json: bool = True) -> str | dict[str, Any]:
        """
        Save the Z-matrix to a JSON formatted string or dictionary.

        Arrays are stored as ``[tolist(), True]`` pairs and NumPy integer
        scalars are converted to Python ``int`` so both return modes can be
        restored with :meth:`from_json`.

        Args:
            return_json (bool, optional): If True, return a JSON formatted
                string, else return a dictionary. Default is True.

        Returns:
            dict or str: JSON-compatible dict or JSON formatted string of the
                Z-matrix object attributes.
        """
        dumpable: dict[str, Any] = {}
        for k, v in self.__dict__.items():
            if isinstance(v, np.ndarray):
                dumpable[k] = [v.tolist(), True]
            elif isinstance(v, np.integer):
                dumpable[k] = [int(v), False]
            else:
                dumpable[k] = [v, False]
        if return_json:
            return json.dumps(dumpable)
        else:
            return dumpable

    def get_degrees_of_freedom(self) -> None:
        """Set the external, internal and total degree-of-freedom counts for this fragment."""
        if len(self.elements) == 1:
            self.degrees_of_freedom = 3
            self.external_degrees_of_freedom = 3
            self.position_degrees_of_freedom = 3
            self.rotation_degrees_of_freedom = 0
            self.internal_degrees_of_freedom = 0
        else:
            self.degrees_of_freedom = 7 + self.torsion_refinable.sum()
            self.external_degrees_of_freedom = 7
            self.position_degrees_of_freedom = 3
            self.rotation_degrees_of_freedom = 4
            self.internal_degrees_of_freedom = self.torsion_refinable.sum()

    # def update_refinable_indices(self):
    #    self.bond_refinable_indices = np.where(self.bond_refinable == 1)[0]
    #    self.angle_refinable_indices = np.where(self.angle_refinable == 1)[0]
    #    self.torsion_refinable_indices = np.where(
    #                                           self.torsion_refinable == 1)[0]
    #    self.remove_H_from_zm()
    #    self.coords_radians_no_H = self.zm_angles_to_radians(self.coords_no_H)

    def remove_H_from_zm(self) -> None:
        """
        Remove hydrogen atoms from the Z-matrix.

        Heavy atoms keep their original order and connection tables are remapped
        into the no-H index space. ``n_H_connected`` records, for each remaining
        heavy atom, how many hydrogen atoms were bonded to it in the original
        Z-matrix.

        Raises:
            ValueError: If the Z-matrix contains only hydrogen atoms, so there
                are no heavy atoms into which connections can be remapped.
        """
        coords_no_H, bond_connection_no_H = [], []
        angle_connection_no_H, torsion_connection_no_H = [], []
        bond_refinable_no_H, angle_refinable_no_H = [], []
        torsion_refinable_no_H, elements_no_H = [], []
        atom_names_no_H = []
        occus_no_H = []
        old_vs_new_index = []
        n_H_connected = np.zeros_like(self.bond_connection)
        i = 1
        j = 0
        for x in zip(
            self.elements,
            self.coords,
            self.bond_refinable,
            self.angle_refinable,
            self.torsion_refinable,
            self.bond_connection,
            self.angle_connection,
            self.torsion_connection,
            self.atom_names,
            self.occus,
        ):
            if x[0] != "H":
                old_vs_new_index.append([i, i - j])
                elements_no_H.append(x[0])
                coords_no_H.append(x[1])
                bond_refinable_no_H.append(x[2])
                angle_refinable_no_H.append(x[3])
                torsion_refinable_no_H.append(x[4])
                bond_connection_no_H.append(x[5])
                angle_connection_no_H.append(x[6])
                torsion_connection_no_H.append(x[7])
                atom_names_no_H.append(x[8])
                occus_no_H.append(x[9])
            if x[0] == "H":
                parent = int(x[5])
                if parent > 0:
                    n_H_connected[parent - 1] += 1
                j += 1
            i += 1
        if not old_vs_new_index:
            raise ValueError(
                "Cannot remove hydrogens from a Z-matrix with no heavy atoms"
            )
        old_vs_new_index_array = np.vstack(old_vs_new_index)
        coords_no_H_array = np.array(coords_no_H)
        bond_connection_no_H_array = np.array(bond_connection_no_H).astype(int)
        angle_connection_no_H_array = np.array(angle_connection_no_H).astype(int)
        torsion_connection_no_H_array = np.array(torsion_connection_no_H).astype(int)
        bond_refinable_no_H_array = np.array(bond_refinable_no_H).astype(int)
        angle_refinable_no_H_array = np.array(angle_refinable_no_H).astype(int)
        torsion_refinable_no_H_array = np.array(torsion_refinable_no_H).astype(int)
        n_H_connected_array = n_H_connected[np.array(self.elements) != "H"]
        occus_no_H_array = np.array(occus_no_H)

        for x in old_vs_new_index_array:
            bond_connection_no_H_array[bond_connection_no_H_array == x[0]] = x[1]
            angle_connection_no_H_array[angle_connection_no_H_array == x[0]] = x[1]
            torsion_connection_no_H_array[torsion_connection_no_H_array == x[0]] = x[1]

        self.coords_no_H = coords_no_H_array
        self.bond_connection_no_H = bond_connection_no_H_array
        self.angle_connection_no_H = angle_connection_no_H_array
        self.torsion_connection_no_H = torsion_connection_no_H_array
        self.bond_refinable_no_H = bond_refinable_no_H_array
        self.angle_refinable_no_H = angle_refinable_no_H_array
        self.torsion_refinable_no_H = torsion_refinable_no_H_array
        self.elements_no_H = elements_no_H
        self.atom_names_no_H = atom_names_no_H
        self.n_H_connected = n_H_connected_array
        self.occus_no_H = occus_no_H_array

        self.bond_refinable_indices_no_H = np.where(self.bond_refinable_no_H == 1)[0]
        self.angle_refinable_indices_no_H = np.where(self.angle_refinable_no_H == 1)[0]
        self.torsion_refinable_indices_no_H = np.where(
            self.torsion_refinable_no_H == 1
        )[0]

    def zm_angles_to_radians(self, zm: np.ndarray) -> np.ndarray:
        """
        Convert angles from degrees to radians

        Args:
            zm (numpy array): the Z-matrix coordinates array, shape = n_atoms, 3
                where the second and third columns are bond angles and torsions
                in degrees.

        Returns:
            numpy array: Z-matrix coordinates array, shape = n_atoms, 3
                where the second and third columns are bond angles and torsions
                in radians.
        """
        zm_radians = np.copy(zm)
        zm_radians[:, 1] = np.deg2rad(zm_radians[:, 1])
        zm_radians[:, 2] = np.deg2rad(zm_radians[:, 2])
        return zm_radians

    def zm_to_cart(
        self,
        zm: np.ndarray,
        bond_connection: np.ndarray,
        angle_connection: np.ndarray,
        torsion_connection: np.ndarray,
    ) -> np.ndarray:
        """
        Uses the Natural Extension Reference Frame method to convert from
        Internal to Cartesian coordinates.
        Paper here: https://onlinelibrary.wiley.com/doi/abs/10.1002/jcc.20237
        """

        def cross_product(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            """
            Performs the cross-product of two three-dimensional vectors.
            """
            return np.array(
                [
                    a[1] * b[2] - a[2] * b[1],
                    a[2] * b[0] - a[0] * b[2],
                    a[0] * b[1] - a[1] * b[0],
                ]
            )

        def normalize(vector: np.ndarray) -> np.ndarray:
            """
            Normalize a vector
            """
            return cast(np.ndarray, vector / np.sqrt(np.dot(vector, vector)))

        D2 = _d2_matrix(zm)
        cart = np.zeros_like(D2)
        cart[0:3] = D2[0:3]
        for i in range(3, zm.shape[0]):
            C = cart[bond_connection[i]]
            B = cart[angle_connection[i]]
            A = cart[torsion_connection[i]]
            bc = normalize(C - B)
            AB = B - A
            n = normalize(cross_product(AB, bc))
            n_bc = cross_product(n, bc)
            M = np.vstack((bc, n_bc, n))
            cart[i] = np.dot(M.T, D2[i]) + C
        return cart

    def get_initial_D2_for_torch(self, zm: np.ndarray, ref: Any) -> np.ndarray:
        """
        Used by PyTorch based SDPD for converting internal to external coords.
        The idea is that the NeRF method of internal -> Cartesian uses a D2
        matrix. The elements of this matrix can be modified to accommodate
        changes in the molecule such as torsion angles, bond angles or bond
        lengths.

        Currently, only the torsion angles are refinable, and therefore the
        rest of the D2 matrix is static. All that needs to be done is to
        generate the matrix as normal (see paper for details) and then multiply
        the relevant elements by the torsion angles.

        To accomplish this, generate the D2 matrix, then divide the relevant
        elements by the existing refinable torsion angle values.

        Args:
            zm (numpy array): the molecular z-matrix
            ref (numpy array): The indices of the refinable torsion angles

        Returns:
            numpy array: D2 matrix, with the elements that rely on the
                        refinable torsion angles divided by the initial torsion
                        angles, to speed up internal -> Cartesian conversion.

        Raises:
            ValueError: If a refinable torsion is at a degenerate angle where
                ``sin`` or ``cos`` is zero.
        """

        D2 = _d2_matrix(zm)
        ref_indices = np.asarray(ref, dtype=int)
        if ref_indices.size == 0:
            return D2
        torsion_angles = zm[ref_indices, 2]
        c_p = np.cos(torsion_angles)
        s_p = np.sin(torsion_angles)
        epsilon = 1e-12
        degenerate = (np.abs(c_p) <= epsilon) | (np.abs(s_p) <= epsilon)
        if np.any(degenerate):
            row = int(ref_indices[np.flatnonzero(degenerate)[0]])
            angle_degrees = float(
                np.rad2deg(torsion_angles[np.flatnonzero(degenerate)[0]])
            )
            raise ValueError(
                f"Refinable torsion at atom {row + 1} is {angle_degrees:.6g} degrees; "
                "refinable torsions must not be at 0/90/180/270 degrees because the "
                "NeRF reference matrix cannot be divided by sin or cos of that angle"
            )
        D2[ref_indices, 1] = D2[ref_indices, 1] / c_p
        D2[ref_indices, 2] = D2[ref_indices, 2] / s_p
        return D2
