import sys
import subprocess
import requests
import os
import shutil
import tempfile
import fcntl
import filecmp
import getopt
import re
from datetime import datetime
import time
import math
import random
import json
import numpy as np

import pyrosetta
from pyrosetta import *
from pyrosetta.toolbox import cleanATOM
from pyrosetta.toolbox.mutants import mutate_residue
import pyrosetta.rosetta.core.io
dir(pyrosetta.rosetta.core.io)

from pyrosetta.rosetta.core.pose import append_subpose_to_pose
from pyrosetta.rosetta.core.pose import append_pose_to_pose
from pyrosetta.rosetta.core.pose import initialize_atomid_map
from pyrosetta.rosetta.core.id import AtomID
from pyrosetta.rosetta.core.id import AtomID_Map_AtomID as AtomID_Map
from pyrosetta.rosetta.core.scoring import superimpose_pose
from pyrosetta.rosetta.protocols.grafting import delete_region
from pyrosetta.rosetta.core.scoring import CA_rmsd

#Movemap Factory and Selectors for interface refinement/scoring
from pyrosetta.rosetta.core.select.movemap import MoveMapFactory, move_map_action
from pyrosetta.rosetta.core.select.residue_selector import TrueResidueSelector
from pyrosetta.rosetta.core.select.residue_selector import NeighborhoodResidueSelector
from pyrosetta.rosetta.core.select.residue_selector import OrResidueSelector
from pyrosetta.rosetta.core.select.residue_selector import AndResidueSelector
from pyrosetta.rosetta.core.select.residue_selector import NotResidueSelector
from pyrosetta.rosetta.core.select.residue_selector import ResidueIndexSelector
from pyrosetta.rosetta.core.select.residue_selector import VirtualResidueSelector

from pyrosetta.rosetta.core.scoring.dssp import Dssp
from pyrosetta.rosetta.core.scoring import fa_rep
from pyrosetta.rosetta.core.scoring import fa_atr
from pyrosetta.rosetta.protocols.simple_filters import ShapeComplementarityFilter
from pyrosetta.rosetta.protocols.simple_filters import BuriedUnsatHbondFilter
from pyrosetta.rosetta.protocols.simple_filters import TotalSasaFilter
from pyrosetta.rosetta.protocols.simple_filters import InterfaceSasaFilter
from pyrosetta.rosetta.core.pose.metrics import CalculatorFactory
from pyrosetta.rosetta.core.pose.metrics.simple_calculators import SasaCalculatorLegacy
from pyrosetta.rosetta.protocols.analysis import InterfaceAnalyzerMover

from pyrosetta import PyMOLMover
from pyrosetta.rosetta.core.kinematics import MoveMap
from pyrosetta.rosetta.core.select.movemap import move_map_action
from pyrosetta.rosetta.protocols.symmetry import SetupForSymmetryMover
from pyrosetta.rosetta.core.pose.symmetry import is_symmetric

from pyrosetta.rosetta.protocols.relax import FastRelax
from pyrosetta.rosetta.core.scoring import get_score_function
#from pyrosetta.rosetta.core.scoring import get_fa_score_function
from pyrosetta.rosetta.core.scoring import ScoreFunctionFactory

from pyrosetta.rosetta.protocols.minimization_packing import PackRotamersMover
from pyrosetta.rosetta.core.pack.task import TaskFactory
from pyrosetta.rosetta.core.pack.task.operation import InitializeFromCommandline, RestrictToRepacking, OperateOnResidueSubset, RestrictToRepackingRLT
from pyrosetta.rosetta.protocols.minimization_packing import MinMover
from pyrosetta.rosetta.core.pack.task.operation import PreventRepackingRLT

from pyrosetta.rosetta.numeric import xyzMatrix_double_t, xyzVector_double_t

from matplotlib import pyplot as plt
#-score_symm_complex
pyrosetta.init("-crystal_refine -cryst::refinable_lattice -mute all")
rosetta.basic.options.set_real_option("cryst:interaction_shell",12.0)
calculator_factory = CalculatorFactory.Instance()
if not calculator_factory.check_calculator_exists("sasa"):
	calculator_factory.register_calculator("sasa", SasaCalculatorLegacy())

class TELSetta:
	"""Using PyRosetta, creates a 1TEL fusion to a target protein to create a TFC (TELSAM Fusion Construct), docks the TFC against itself in the P65 space group at several\
 rotational offsets about the C-axis of the unit cell and distance offsets with respect to the A and B lengths of the unit cell, scores each docking\
 attempt, and returns a list of scores with their associated settings.\n
	Accepts as arguments (-flag "arg"):\n
	-t "TELSAM_version" (ie. "1TEL" or a PDB with 1TEL such as "7TDY", "9ZNB"): Directions for which PDB to fuse to or which PDB to align a custom fusion to;\n
	-c "client_pdb" (PDB): PDB id to fetch or path to a PDB file;\n
	-l "linker_variant" (+int): number of amino acids to place in the rigid helical fusion between 1TEL and the client;\n
	-u "unit_cell_ab" ("+int:+int"): unit cell size(s) (inclusive) in which to place the TFCs to be docked. Optional; mainly used if you're trying to reproduce a precise docking;\n
	-d "degree_rotation" ("int:int"): the degree(s) (inclusive) of rotation offset by which to turn the TFCs about the C axis in the crystal's default unit cell;\n
	-r DEPRECATED: "remake_TELSAM" (bool): deprecated in favor of recreating the 1TEL subunit only when its path doesn't exist;\n
	-o "optimize" (bool): indicating whether a precise set of inputs including a starting linker_variant, rotation, and unit_cell_ab should be further refined via Monte Carlo;\n
	-e "exhaustive": bool indicating whether all poses should be modeled and scored, or whether Monte Carlo sampling should proceed;\n
	-s "client_start_residue" (+int): the residue number in the client protein from which to begin fusion;\n
	-n "native_pdb" (PDB): PDB id of a native structure to compare to the final solution;\n
	-w "job_directory": directory for files generated by this run;\n
	-j "job": the current job label, used to keep parallel output files separate; the average user should never need this flag, as it's handled by TELSetta.sh;
	"""
	def __init__(self):
		#Directories
		self.base = os.path.dirname(__file__)
		os.makedirs(self.base,exist_ok=True)
		self.input_models_path = os.path.join(self.base,'input_models')
		os.makedirs(self.input_models_path,exist_ok=True)
		self.clients_path = os.path.join(self.input_models_path,'clients')
		os.makedirs(self.clients_path,exist_ok=True)
		self.telsam_in_sgs_path = os.path.join(self.input_models_path,'TELSAM_in_SGs')
		os.makedirs(self.telsam_in_sgs_path,exist_ok=True)
		self.job_directory = self.base
		self.job = ""
		#Protein Engineering Flags
		self.TELSAM_version = "1TEL"
		self.client_pdb = None
		self.client_path = None
		self.fusion_pdb = None
		self.custom = False
		self.client_start_residue = None
		self.linker_variant = None
		self.unit_cell_ab = None
		self.unit_cell_ab_start = None
		self.unit_cell_ab_end = None
		self.degree_rotation = None
		self.degree_rotation_start = None
		self.degree_rotation_end = None
		self.optimize = False
		self.exhaustive = False
		self.centroids = False
		self.symmdef_generating =  True
		self.fa_rep_cutoff = 40000.0
		self.headers = {
			"User-Agent": (
			"Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
			"AppleWebKit/537.36 (KHTML, like Gecko) "
			"Chrome/125.0 Safari/537.36"
			)
		}
		try:
			optlist, args = getopt.getopt(sys.argv[1:], "t:c:l:u:d:r:oes:n:g:f:w:j:")
			for o, a in optlist:
				if o == '-w':
					self.job_directory = os.path.abspath(a)
				elif o == '-j':
					self.job = a
			self.job_suffix = f"_{self.job}" if self.job else ""
			self.output_models_path = os.path.join(self.job_directory,'output_models')
			os.makedirs(self.output_models_path,exist_ok=True)
			for o, a in optlist:
				if o == '-w':
					continue
				elif o == '-f':
					if a!="":
						if not os.path.exists(os.path.join(self.input_models_path,os.path.basename(a))):
							subprocess.run(["cp",a,os.path.join(self.input_models_path,os.path.basename(a))],check=True)
						self.fusion_pdb = os.path.join(self.input_models_path,os.path.basename(a))
						print(f'self.fusion_pdb:{self.fusion_pdb}')
						self.custom = True
						self.exhaustive_search()
						break
				elif o == '-t':
					self.TELSAM_version = a
					if self.TELSAM_version == "1TEL":
						self.TELSAM_version = "7N1O"
					self.TELSAM_path = os.path.join(self.telsam_in_sgs_path,f"{self.TELSAM_version}_with_linker.pdb")
				elif o == '-c':
					if ".pdb" not in a:
						self.client_pdb = a
					else:
						self.client_path = os.path.join(self.clients_path,os.path.basename(a))
						if os.path.abspath(a) != os.path.abspath(self.client_path):
							client_clean_path = f"{os.path.splitext(self.client_path)[0]}.clean.pdb"
							client_lock_path = f"{os.path.splitext(self.client_path)[0]}.lock"
							with open(client_lock_path,"a") as lock_file:
								fcntl.flock(lock_file,fcntl.LOCK_EX)
								if not os.path.exists(self.client_path) or not filecmp.cmp(a,self.client_path,shallow=False):
									with tempfile.NamedTemporaryFile(dir=self.clients_path,delete=False) as temp_file:
										temp_path = temp_file.name
									try:
										shutil.copy2(a,temp_path)
										os.replace(temp_path,self.client_path)
										if os.path.exists(client_clean_path):
											os.remove(client_clean_path)
									finally:
										if os.path.exists(temp_path):
											os.remove(temp_path)
						self.client_pdb = os.path.splitext(os.path.basename(a))[0]
				elif o == '-s':
					if a!="":
						self.client_start_residue = int(a)
				elif o == '-l':
					if a!="":
						self.linker_variant = int(a)
				elif o =='-u':
					if a!="":
						if ":" in a:
							self.unit_cell_ab_start = int(float(a[:str.find(a,":")]))
							self.unit_cell_ab_end = int(float(a[str.find(a,":")+1::]))
						else:
							self.unit_cell_ab = float(a)
				elif o == '-d':
					if a!="":
						if ":" in a:
							self.degree_rotation_start = int(float(a[:str.find(a,":")]))
							self.degree_rotation_end = int(float(a[str.find(a,":")+1::]))
						else:
							self.degree_rotation = int(float(a))
				elif o == '-o':
					self.optimize = True
				elif o == '-e':
					self.exhaustive = True
				elif o == '-n':
					self.native_pdb = a
					self.native_pdb_path = os.path.join(self.telsam_in_sgs_path,f"{self.native_pdb}_with_linker.pdb")
				elif o == '-j':
					self.job = a
				else:
					print(f'Unhandled argument: {o}')
					sys.exit(1)
			if args:
				print(f'Unexpected arguments: {args}')
				sys.exit(1)
			if not self.optimize:
				self.centroids = False
			if self.linker_variant is None:
				self.linker_variant = 0
		except getopt.GetoptError as err:
			print(err)
			sys.exit(1)

		self.interfaced = False
		self.scores = {True:200000,False:200000}
		score_suffix = f"_{self.job}" if self.job else ""
		self.scores_files = {
			True:os.path.join(self.job_directory,f'interfaced_scores_file{score_suffix}.txt'),
			False:os.path.join(self.job_directory,f'scores_file{score_suffix}.txt')
		}
		self.min_score_pdbs = {True:None,False:None}

		self.pmm = PyMOLMover()
		self.pmm.keep_history(True)
		self.energies_vs_ucab_vs_deg = {'linker':[],'energy':[],'fa_rep':[],'ucab':[],'deg':[]}
		self.interfaced_energies_vs_ucab_vs_deg = {'linker':[],'delta energy':[],'delta fa_rep':[],'ucab':[],'deg':[]}
		self.furthest_x = 0
		self.to_fullatom = SwitchResidueTypeSetMover("fa_standard")
		self.setup_for_refinement()
		if self.fusion_pdb == None:
			self.validate_TELSAM()

	def send_to_pymol(self,pose):
		"""This command should fix all those pesky ugly chains that look like chunky tubes with no secondary structure.
		It's just for looks though, so I'll not be using it for now."""
		dssp = Dssp(pose)
		dssp.insert_ss_into_pose(pose)
		self.pmm.apply(pose)
		self.pmm.send_ss(pose, pose.secstruct())

	def setup_for_refinement(self):
		"""Assigns self.sf as get_score_function()\n
		Assigns self.relax as FastRelax()\n
		Changes FastRelax settings by running self.relax.set_scorefxn(self.sf)\n
		Creates a task factory and reinitializes from command line and restricts to repacking???\n
		Assigns self.packer as PackRotamersMover(self.sf)
		Changes PackRotamersMover settings by applying the previously-made task factory???\n
		Assigns self.min_mover as MinMover(), applies the score_function to its settings and applies the "lbfgs_armijo_nonmonotone" setting as its min_type.\n
		"""
		#################### SETUP FOR REFINEMENT ##########################
		self.sf = get_score_function()
		self.sf.set_weight(rosetta.core.scoring.coordinate_constraint, 1.0)
		self.sf.set_weight(rosetta.core.scoring.atom_pair_constraint, 1.0)
		self.interface_sf = self.sf.clone()
		self.interface_sf.set_weight(rosetta.core.scoring.coordinate_constraint, 0.0)
		self.interface_sf.set_weight(rosetta.core.scoring.atom_pair_constraint, 0.0)
		#self.sf = ScoreFunctionFactory.create_score_function("beta_nov16_cart")
		#Relax mover
		self.relax = FastRelax(self.sf,2)
		self.relax.max_iter(100)

		tf = TaskFactory()
		tf.push_back(InitializeFromCommandline())
		tf.push_back(RestrictToRepacking())

		#Packer Mover
		self.packer = PackRotamersMover(self.sf)
		self.packer.task_factory(tf)

		self.min_mover = MinMover()
		self.min_mover.score_function(self.sf)
		self.min_mover.min_type("lbfgs_armijo_nonmonotone")

	def validate_TELSAM(self):
		"""Confirm that each variant of TELSAM in each space group to be tested has been created 
		previously."""
		with open(os.path.join(self.telsam_in_sgs_path,'models_to_fit.txt'), 'r') as file:
			lines = file.readlines()
			for line in lines:
				line = line.strip()
				if not os.path.exists(os.path.join(self.telsam_in_sgs_path,f'{line}_with_linker.pdb')):
					self.remake_TELSAM(line)

	def add_coordinate_constraints(self, pose, standard_deviation=2,tolerance=1):
		"""Restrain TELSAM coordinates and preserve client geometry with weak distance restraints."""
		TELS_func = rosetta.core.scoring.func.HarmonicFunc(0.0, 1.0)
		reference_atom = AtomID(1, 1)
		for chain in range(1, pose.num_chains() + 1):
			chain_start = pose.chain_begin(chain)
			chain_end = pose.chain_end(chain)
			client_start = (
				chain_start
				+ self.TELSAM.chain_end(1)
				- 17
				+ self.linker_variant
			)
			module_end = min(client_start, chain_end + 1)
			for residue in range(chain_start, module_end):
				for atom in range(1, pose.residue(residue).natoms() + 1):
					atom_id = AtomID(atom, residue)
					constraint = rosetta.core.scoring.constraints.CoordinateConstraint(
						atom_id,
						reference_atom,
						pose.xyz(atom_id),
						TELS_func,
					)
					pose.add_constraint(constraint)

		for chain in range(1,pose.num_chains()+1):
			client_start = (
				pose.chain_begin(chain)
				+ self.TELSAM.chain_end(1)
				- 17
				+ self.linker_variant
			)
			for first_residue in range(client_start, pose.chain_end(chain)+1):
				if pose.residue(first_residue).is_virtual_residue():
					continue
				for second_residue in range(first_residue + 7, pose.chain_end(chain)+1):
					if pose.residue(second_residue).is_virtual_residue():
						continue
					first_atom_id = AtomID(pose.residue(first_residue).atom_index("CA"), first_residue)
					second_atom_id = AtomID(pose.residue(second_residue).atom_index("CA"), second_residue)
					distance = pose.xyz(first_atom_id).distance(pose.xyz(second_atom_id))
					client_func = rosetta.core.scoring.func.FlatHarmonicFunc(
						distance,
						standard_deviation,
						tolerance,
					)
					constraint = rosetta.core.scoring.constraints.AtomPairConstraint(
						first_atom_id,
						second_atom_id,
						client_func,
					)
					pose.add_constraint(constraint)

	def passes_fa_rep_filter(self, pose):
		"""Return False when the pose has excessive repulsive energy."""
		self.sf(pose)
		fa_rep_energy = pose.energies().total_energies()[pyrosetta.rosetta.core.scoring.fa_rep]*self.sf.get_weight(pyrosetta.rosetta.core.scoring.fa_rep)
		passes = fa_rep_energy <= self.fa_rep_cutoff
		print(f"fa_rep: {fa_rep_energy:.3f} (cutoff: {self.fa_rep_cutoff:.3f})")
		return passes

	def refine_fusion(self,pose) -> float:
		"""Creates a movemap, freezing bb and chi angles, then unfreezing the atoms that are outside of the 1TEL module.\n
		Then, changes self.min_mover to have the movemap that was just created.\n
		Then, applies self.min_mover to the current pose.\n
		Then, changes self.relax to have the previous movemap as well.\n
		Then, initializes a TaskFactory that reinitializes from command line and restricts to repacking???\n
		Then, changes self.relax by setting the previously made TaskFactory in it.\n
		Then, applies self.relax to the passed pose.\n
		Finally, returns the energy of the pose from self.sf(pose)"""
		####################### MOVEMAP REFINEMENT (Must be re-setup after pose is symmetrized) #################
		#It may be okay to just have it here and then call the min_mover.movemap and relax.set_movemap functions later.
		movemap = MoveMap()
		movemap.set_bb(False)
		movemap.set_chi(False)
		#The following line specifies the entirety of the client protein as well as the residues that were connected to the client's first alpha helix
		#for every chain. Later, this information is passed into the min_mover as the list of residues that are allowed to move and in what ways they can move.
		#Theoretically, the 1TEL subunit itself should not change much.
		for chain in range(1,pose.num_chains()+1):
			for i in range(pose.chain_end(chain)-self.client_pose.total_residue()-17+self.linker_variant,pose.chain_end(chain)+1):
				movemap.set_bb(i, True)
				movemap.set_chi(i, True)
		#Refine gently
		self.min_mover.movemap(movemap)
		#self.packer.apply(pose)
		self.min_mover.apply(pose)
		self.relax.set_movemap(movemap)
		tf = TaskFactory()
		tf.push_back(InitializeFromCommandline())
		tf.push_back(RestrictToRepacking())
		self.relax.set_task_factory(tf)
		self.relax.apply(pose)
		energy = self.sf(pose)
		return energy
		##############################################################################################

	def bound_separated_interface_energy(self, pose):
		"""Score chain A against the remaining explicit crystal chains without repacking."""
		explicit_pose = pose.clone()
		if is_symmetric(explicit_pose):
			rosetta.core.pose.symmetry.make_asymmetric_pose(explicit_pose)

		virtual_residues = [
			residue
			for residue in range(1, explicit_pose.total_residue() + 1)
			if explicit_pose.residue(residue).is_virtual_residue()
		]
		for residue in reversed(virtual_residues):
			explicit_pose.delete_residue_slow(residue)

		if explicit_pose.num_chains() < 2:
			raise ValueError("Bound-versus-separated scoring requires at least two chains")

		chains = explicit_pose.split_by_chain()
		chain_a = chains[1]
		other_chains = Pose()
		for chain in range(2, len(chains) + 1):
			append_pose_to_pose(other_chains, chains[chain], True)

		bound_score = self.interface_sf(explicit_pose)
		separated_score = self.interface_sf(chain_a) + self.interface_sf(other_chains)
		interface_energy = bound_score - separated_score
		bound_fa_rep = (explicit_pose.energies().total_energies()[pyrosetta.rosetta.core.scoring.fa_rep])*self.interface_sf.get_weight(pyrosetta.rosetta.core.scoring.fa_rep)
		separated_fa_rep = (chain_a.energies().total_energies()[pyrosetta.rosetta.core.scoring.fa_rep] + other_chains.energies().total_energies()[pyrosetta.rosetta.core.scoring.fa_rep])*self.interface_sf.get_weight(pyrosetta.rosetta.core.scoring.fa_rep)
		interface_fa_rep = bound_fa_rep - separated_fa_rep
		print(f"Bound score: {bound_score:.3f}")
		print(f"Separated score: {separated_score:.3f}")
		print(f"Bound - separated interface energy: {interface_energy:.3f}")
		return interface_energy, interface_fa_rep

	def interface_refine(self,pose) -> tuple:
		"""Accepts a symmetric pose.
		First, creates chain selectors for all chains.\n
		Then, creates NeighborhoodResidueSelectors that accept the chain selectors as arguments...\n
		Then, creates an OrResidueSelector that accepts both NeighborhoodResidueSelectors as arguments...\n
		Then, actually generates a selection by applying the previous selector on the pose.\n
		Creates a movemap_factory that disables movement of the bb and chi angles for all but the interface selector\n
		Creates a TaskFactory to restrict to repacking\n
		Changes self.relax by setting the movemap factory and task factory to it.\n
		Relaxes the passed pose.\n
		Pushes to PyMOL.\n
		Tries to run the InterfaceAnalyzerMover("A_BCDEFG...") and return interface dg. On a failure, instead runs normal 
		refinement and returns the program to non-interfaced mode.\n
		In the future, the migration between non-interfaced and interfaced modes may be a good indicator that we
		should switch into a higher-granularity docking simulation."""
		chain_sels = [
			ResidueIndexSelector(
				f"{pose.chain_begin(chain)}-{pose.chain_end(chain)}"
			)
			for chain in range(1, pose.num_chains() + 1)
		]

		interface_sels = []
		chain_A_neighbor_sel = NeighborhoodResidueSelector(chain_sels[0],4,False)#Create a neighborhood residue selector for chain A
		for chain_sel in chain_sels[1:]:#Walk through all the chain selectors in the chain_sels list, but skip the chain A selector
			neighbor_sel = NeighborhoodResidueSelector(chain_sel, 4, False)#Create a neighborhood residue selector for every chain
			interface_sel = OrResidueSelector(chain_A_neighbor_sel,neighbor_sel)#Create an interface selector; basically, select all atoms that are in both chain A and the current neighborhood selector
			interface_sels.append(interface_sel)#Add each interface selector to the interface_sels list

		# Combine all interfaces
		all_interface_sel = interface_sels[0]#Initialize an interface_selection that includes only the selector for A:B, then...
		for sel in interface_sels[1:]:#Walk through all the other interface_selections
			all_interface_sel = OrResidueSelector(all_interface_sel,sel)#Change the all_interface_sel so that it counts both those previously mentioned and any in the current interface_selection
		module_ranges = []
		for chain in range(1, pose.num_chains() + 1):
			first_module_residue = pose.chain_begin(chain)
			last_module_residue = min(
				first_module_residue + self.TELSAM.chain_end(1)-17+self.linker_variant - 1,
				pose.chain_end(chain),
			)
			if first_module_residue <= last_module_residue:
				module_ranges.append(f"{first_module_residue}-{last_module_residue}")
		module_selector = ResidueIndexSelector(",".join(module_ranges))
		excluded_selector = OrResidueSelector(module_selector, VirtualResidueSelector())
		all_interface_sel = AndResidueSelector(
			all_interface_sel,
			NotResidueSelector(excluded_selector),
		)
		non_interface_sel = NotResidueSelector(all_interface_sel)#Finally, create a selector that includes all the atoms not in all_interface_sel

		movemap_factory = MoveMapFactory()
		movemap_factory.add_bb_action(move_map_action.mm_disable,TrueResidueSelector())
		movemap_factory.add_chi_action(move_map_action.mm_disable,TrueResidueSelector())
		movemap_factory.add_bb_action(move_map_action.mm_enable,all_interface_sel)
		movemap_factory.add_chi_action(move_map_action.mm_enable,all_interface_sel)

		tf = TaskFactory()
		tf.push_back(RestrictToRepacking())
		tf.push_back(OperateOnResidueSubset(PreventRepackingRLT(),non_interface_sel))
		self.relax.set_movemap_factory(movemap_factory)
		self.relax.set_task_factory(tf)
		print(f'relaxing at: {datetime.now().strftime("%H:%M:%S")}')
		self.relax.apply(pose)
		print(f'Shape complementarity: {ShapeComplementarityFilter().report_sm(pose)}')
		print(f"Buried unsatisfied interfacial polars: {BuriedUnsatHbondFilter().report_sm(pose)}")
		print(f'Interface SASA: {InterfaceSasaFilter().report_sm(pose)}')
		try:
			interface_energy, interface_fa_rep = self.bound_separated_interface_energy(pose)
			self.interfaced = True
		except Exception as e:
			print(f'Bound-versus-separated scoring failed: {e}')
			score = self.refine_fusion(pose)
			self.interfaced = False
			return score, None
		"""
		iam_pose = pose.clone()
		if is_symmetric(iam_pose):
			rosetta.core.pose.symmetry.make_asymmetric_pose(iam_pose)
		iam_pose.remove_constraints()
		virtual_residues = [
			residue
			for residue in range(1, iam_pose.total_residue() + 1)
			if iam_pose.residue(residue).is_virtual_residue()
		]
		for residue in reversed(virtual_residues):
			iam_pose.delete_residue_slow(residue)
		iam_pose.pdb_info(rosetta.core.pose.PDBInfo(iam_pose))
		rosetta.core.pose.set_reasonable_fold_tree(iam_pose)

		fixed_chains = rosetta.std.set_int_t()
		fixed_chains.add(1)
		self.iam = InterfaceAnalyzerMover(fixed_chains)
		self.iam.set_scorefunction(self.interface_sf)
		self.iam.set_compute_separated_sasa(True)
		self.iam.set_calc_dSASA(True)
		self.iam.set_compute_interface_energy(True)
		try:
			self.iam.apply(iam_pose)
			print(f'fixed_chains: {self.iam.get_fixed_chains()}')
			print(f'InterfaceAnalyzerMover interface dG: {self.iam.get_interface_dG()}')
			print(f'Complex Energy: {self.iam.get_complex_energy()}')
			print(f'csasa: {self.iam.get_complexed_sasa()}')
			print(f'dsasa: {self.iam.get_interface_delta_sasa()}')
			print(f'interface_set: {self.iam.get_interface_set()}')
		except Exception as e:
			print(f'InterfaceAnalyzerMover diagnostics failed: {e}')
		"""
		return interface_energy, interface_fa_rep

	def get_CRYST1(self,pdb):
		"""Accepts a PDB file and returns the CRYST1 line from that file as a tuple with (a,b,c,alpha,beta,gamma)."""
		with open(pdb, 'r') as s:
			for line in s:
				if "CRYST1" in line:
					p = re.compile(r'\d+\.\d+')
					cryst1_vals = p.findall(line)
					a, b, c, alpha, beta, gamma = [float(x) for x in cryst1_vals[0:6]]
					return (a, b, c, alpha, beta, gamma)

	def add_CRYST1(self,new_pdb,old_pdb):
		"""Copies CRYST1 data from the old_pdb into the new_pdb."""
		new_path = os.path.join(self.base,new_pdb)
		old_path = os.path.join(self.base,old_pdb)
		with open(new_path, 'r') as file:
			pdb_lines = file.readlines()
			new_cryst1 = next((line for line in pdb_lines if line.startswith("CRYST1")), None)
		with open(old_path, 'r') as file:
			cryst1 = next((line for line in file if line.startswith("CRYST1")), new_cryst1)

		pdb_lines = [line for line in pdb_lines if not line.startswith("CRYST1")]
		if cryst1 is not None:
			insert_at = next((i for i, line in enumerate(pdb_lines)
						  if line.startswith(("ATOM  ", "HETATM", "MODEL "))), len(pdb_lines))
			pdb_lines.insert(insert_at, cryst1)

		with open(new_path, 'w') as file:
			file.writelines(pdb_lines)
		
	def change_cell(self,read_file,write_file,wa=None,wb=None,wc=None):
		"""Copies the read_file PDB into a new write_file PDB at the given path, supplying it with an altered CRYST1 line as the user
		specifies. wa becomes the new a, wb becomes the new b, wc becomes the new c. The rest of the PDB remains unchanged."""
		with open(write_file, 'w') as file:
			with open(read_file, 'r') as s:
				for line in s:
					if "CRYST1" in line:
						p = re.compile(r'\d+\.\d+')
						cryst1_vals = p.findall(line)
						a, b, c = [float(x) for x in cryst1_vals[0:3]]
						if wa!=None:
							a = wa
						if wb!=None:
							b = wb
						if wc!=None:
							c = wc
						alpha, beta, gamma = [float(x) for x in cryst1_vals[3:6]]
						spacegroup = line[55:66].strip()
						z_value = line[66:].strip()
						new_line = (
							f"CRYST1"
							f"{a:9.3f}{b:9.3f}{c:9.3f}"
							f"{alpha:7.2f}{beta:7.2f}{gamma:7.2f} "
							f"{spacegroup:<11}"
							f"{z_value:>4}\n"
						)
						file.write(new_line)
					else:
						file.write(line)

	#Currently, this only works in space group P65, but that's not a problem for this code.
	def rotate_pose(self,pose,deg):
		"""Rotates a pose about the global z-axis."""
		theta = math.radians(deg)
		R = xyzMatrix_double_t()
		R.xx = math.cos(theta)
		R.xy = -math.sin(theta)
		R.xz = 0.0
		R.yx = math.sin(theta)
		R.yy = math.cos(theta)
		R.yz = 0.0
		R.zx = 0.0
		R.zy = 0.0
		R.zz = 1.0
		v = xyzVector_double_t(0.0, 0.0, 0.0) #No translation
		pose.apply_transform_Rx_plus_v(R, v)
		return pose

	def symm_rotate_pose(self,pose,deg):
		"""THIS FUNCTION SHOULD NOT BE USED. While the rotation is geometrically correct as far as I can tell,
		the function does not ensure that the proper number of chains are included in an interaction after the rotation
		is applied. Because SetupForSymmetryMover instantiates a fixed number of chains based on the original pose,
		yet a rotated pose might reach out far enough to touch other chains (or it might no longer make contact with
		certain chains), the method is essentially useless. That means that this application of Rosetta loses any
		potential efficiency gains normally obtained by using a single pose and updating that pose. A new pose MUST
		be created each time you want to score a different unit cell size or rotated version of a TELSAM fusion polymer.
		ALTERNATIVE OPTION:
		Copilot claims that you could build one pose with a 'superset of possible neighbors' that would ensure that
		any rotated pose already includes all the chains it could possibly contact. I haven't yet attempted that,
		but it should be done when we have the code totally finished to see if it will in fact increase efficiency
		(I highly doubt it, as it would require modeling many MANY more atoms)"""
		info = rosetta.core.pose.symmetry.symmetry_info(pose)
		j = info.get_jump_num("SUB")
		assert j > 0 and info.jump_is_independent(j)
		rosetta.protocols.rigid.RigidBodyDeterministicSpinMover(
			j, xyzVector_double_t(0, 0, 1), xyzVector_double_t(0, 0, 0), deg
		).apply(pose)
		
	def chart(self,linker:int):
		"""Primarily makes a heat map of energies related to unit cell ab and degree of rotation for each linker length variant.\n
		Can also be used to make a 3d graph of the relationship between energy, unit cell ab, and degree for each linker length variant.\n
		Relies heavily on matplotlib.
		"""
		fig = plt.figure()
		data = {
			"aboi":[ucab for ucab, l in zip(self.interfaced_energies_vs_ucab_vs_deg['ucab'],self.interfaced_energies_vs_ucab_vs_deg['linker']) if l == linker],
			"doi":[deg for deg, l in zip(self.interfaced_energies_vs_ucab_vs_deg['deg'],self.interfaced_energies_vs_ucab_vs_deg['linker']) if l == linker],
			"eoi":[energy for energy, l in zip(self.interfaced_energies_vs_ucab_vs_deg['delta energy'],self.interfaced_energies_vs_ucab_vs_deg['linker']) if l == linker]
		}
		lookup = {
			(a,d): e
			for a,d,e in zip(data['aboi'],data['doi'],data['eoi'])
		}
		array_data = []
		aboi_set_list = list(set(data['aboi']))
		aboi_set_list.sort()
		doi_set_list = list(set(data['doi']))
		doi_set_list.sort()
		for degree_rotation in doi_set_list:
			row = []
			for unit_cell_ab in aboi_set_list:
				row.append(lookup.get((unit_cell_ab,degree_rotation),0))
			array_data.append(row)
		energy_array = np.array(array_data)
		n_rows = len(doi_set_list)
		n_cols = len(aboi_set_list)
		cell_size=3
		fig,ax = plt.subplots(figsize=(n_cols * cell_size,n_rows*cell_size))
		im = ax.imshow(energy_array)
		ax.set_xticks(range(len(aboi_set_list)),labels=aboi_set_list)
		ax.set_yticks(range(len(doi_set_list)),labels=doi_set_list)
		for i in range(len(doi_set_list)):
			for j in range(len(aboi_set_list)):
				text = ax.text(j,i,"{:.3e}".format(energy_array[i,j]),
				   ha='center',va='center',color='w')
		ax.set_title(f'Energies of UCAB:Degree Combinations for {self.TELSAM_version}-hlx{linker}-{self.client_pdb}')
		fig.savefig(os.path.join(self.job_directory,f"Energies of UCAB_Degree Combinations for {self.TELSAM_version}-{linker}-{self.client_pdb}{self.job_suffix} Heatmap"))
		with open(os.path.join(self.job_directory,f"{linker}{self.job_suffix}_chart.json"),"w") as file:
			json.dump(data,file,indent=4)
		fig.clear()
		
		#print(data["aboi"][::],data["doi"][::],data["eoi"][::])
		ax = fig.add_subplot(projection='3d')
		ax.scatter(data["aboi"],data["doi"],data["eoi"])
		ax.set_title(f'Energies of UCAB:Degree Combinations for {self.TELSAM_version}-{linker}-{self.client_pdb}')
		ax.set_xlabel('Unit Cell AB Length (Angstroms)')
		ax.set_ylabel('Degree of Polymer Rotation (Degrees)')
		ax.set_zlabel('Energy (REU)')
		fig.savefig(os.path.join(self.job_directory,f"Energies of UCAB_Degree Combinations for {self.TELSAM_version}-{linker}-{self.client_pdb}{self.job_suffix} 3D"))
		plt.close(fig)

	def remake_TELSAM(self,sg_pdb:str):
		#Remove old files.
		if os.path.exists(os.path.join(self.telsam_in_sgs_path,f'{sg_pdb}_with_linker.pdb')):
			os.remove(os.path.join(self.telsam_in_sgs_path,f'{sg_pdb}_with_linker.pdb'))

		#Get 2QAR from the pdb (it contains our most convenient linker region.)
		url = f"https://files.rcsb.org/download/2QAR.pdb"
		pdb_text = requests.get(url,headers=self.headers).text
		with open(os.path.join(self.telsam_in_sgs_path,"2QAR.pdb"),"w") as file:
			file.write(pdb_text)
		cleanATOM(os.path.join(self.telsam_in_sgs_path,"2QAR.pdb"))
		os.remove(os.path.join(self.telsam_in_sgs_path,"2QAR.pdb"))

		#Grab linker portion of 2QAR
		linker_pose = Pose()
		_2QAR_pose = pose_from_pdb(os.path.join(self.telsam_in_sgs_path,"2QAR.clean.pdb"))
		os.remove(os.path.join(self.telsam_in_sgs_path,"2QAR.clean.pdb"))
		append_subpose_to_pose(linker_pose,_2QAR_pose,_2QAR_pose.chain_end(2)-25,_2QAR_pose.chain_end(2))
		
		if self.linker_variant>=16:
			####################################### EXTEND HELIX AS NEEDED ###############################################
			#Extend TELSAM's helix by 7 amino acids.
			helix_extender = Pose()
			#Grab the last 11 residues in TELSAM:
			append_subpose_to_pose(helix_extender,linker_pose,linker_pose.chain_end(1)-10,linker_pose.chain_end(1))
			#Align those residues to the end of the helix over 4 amino acids (effectively copying the helix and shifting it over on top of itself)
			T_residues_to_superimpose = range(linker_pose.chain_end(1)-3,linker_pose.chain_end(1)+1)
			H_residues_to_superimpose = range(helix_extender.chain_begin(1),helix_extender.chain_begin(1)+4)
			helix_atom_map = AtomID_Map()
			initialize_atomid_map(helix_atom_map, helix_extender, AtomID())
			for HR, TR in zip(H_residues_to_superimpose,T_residues_to_superimpose):
				H_atom = AtomID(helix_extender.residue(HR).atom_index("CA"), HR)
				T_atom = AtomID(linker_pose.residue(TR).atom_index("CA"), TR)
				helix_atom_map.set(H_atom,T_atom)
			superimpose_pose(helix_extender,linker_pose,helix_atom_map)

			#Delete 4-aa overlap
			delete_region(linker_pose,linker_pose.chain_end(1)-3,linker_pose.chain_end(1))
			#Fuse
			append_pose_to_pose(linker_pose,helix_extender,new_chain=False)
			linker_pose.conformation().declare_chemical_bond(linker_pose.chain_end(1)-helix_extender.total_residue(),"C",linker_pose.chain_end(1)-helix_extender.total_residue()+1,"N")
			mutate_residue(linker_pose,90,"A",5)
			mutate_residue(linker_pose,92,"K",5)
		
		#Get the given space group PDB (SGPDB)
		url = None
		pdb_text = None
		if ".pdb" not in sg_pdb:
			url = f"https://files.rcsb.org/download/{sg_pdb}.pdb"
			pdb_text = requests.get(url,headers=self.headers).text
		with open(os.path.join(self.telsam_in_sgs_path,f"{sg_pdb}.pdb"),"w") as file:
			file.write(pdb_text)
		cleanATOM(os.path.join(self.telsam_in_sgs_path,f"{sg_pdb}.pdb"))
		#Don't remove the {sg_pdb}.pdb yet because it has crystallographic information we want to get later.
		sg_full_pose = pose_from_pdb(os.path.join(self.telsam_in_sgs_path,f"{sg_pdb}.clean.pdb"))
		sg_pose = Pose()
		append_subpose_to_pose(sg_pose,sg_full_pose,sg_full_pose.chain_begin(1),min(sg_full_pose.chain_end(1),115))
		################### ATTACH LINKER ONTO SG_PDB ##############################
		#Superimpose CA atoms of the linker onto the sg_pdb
		sg_linker_begin = None
		linker_region = 'YELLQHI'
		for resi in range(sg_pose.chain_begin(1),sg_pose.chain_end(1)+1):
			resis_to_compare=""
			for comp_resi in range(len(linker_region)):
				resis_to_compare=resis_to_compare+sg_pose.residue(resi+comp_resi).name1()
			if resis_to_compare==linker_region:
				sg_linker_begin=resi
				break
		sg_residues_to_superimpose = range(sg_linker_begin,sg_linker_begin+len(linker_region))
		linker_residues_to_superimpose = range(linker_pose.chain_begin(1),linker_pose.chain_begin(1)+len(linker_region))
		atom_map = AtomID_Map()
		initialize_atomid_map(atom_map, linker_pose, AtomID())
		for LR, SR in zip(linker_residues_to_superimpose,sg_residues_to_superimpose):
			L_atom = AtomID(linker_pose.residue(LR).atom_index("CA"), LR)
			S_atom = AtomID(sg_pose.residue(SR).atom_index("CA"), SR)
			atom_map.set(L_atom,S_atom)
		superimpose_pose(linker_pose,sg_pose,atom_map)
		delete_region(sg_pose,sg_linker_begin,sg_pose.chain_end(1))
		append_pose_to_pose(sg_pose,linker_pose,new_chain=False)
		sg_pose.conformation().declare_chemical_bond(sg_linker_begin,"C",sg_linker_begin+1,"N")
		no_mut_region = 'AHLRLQPIYWSRDDVAQWLKWAENEFSL'
		no_mut_alignment = None
		for resi in range(sg_pose.chain_begin(1),sg_pose.chain_end(1)+1):
			no_mut_comp = ""
			for no_mut_resi in range(len(no_mut_region)):
				try:
					no_mut_comp=no_mut_comp+sg_pose.residue(resi+no_mut_resi).name1()
				except Exception as e:
					print(f'error: {e}, number was: {resi}+{no_mut_resi}')
			if no_mut_comp == no_mut_region:
				no_mut_alignment = resi
				break
		delete_region(sg_pose,sg_pose.chain_begin(1),no_mut_alignment-1)
		no_mut_alignment=1
		sg_pose.prepend_polymer_residue_before_seqpos(rosetta.core.conformation.ResidueFactory.create_residue(sg_pose.residue_type_set_for_pose().name_map("PRO")), 1, True)
		sg_pose.prepend_polymer_residue_before_seqpos(rosetta.core.conformation.ResidueFactory.create_residue(sg_pose.residue_type_set_for_pose().name_map("LEU")), 1, True)
		sg_pose.prepend_polymer_residue_before_seqpos(rosetta.core.conformation.ResidueFactory.create_residue(sg_pose.residue_type_set_for_pose().name_map("ARG")), 1, True)
		sg_pose.prepend_polymer_residue_before_seqpos(rosetta.core.conformation.ResidueFactory.create_residue(sg_pose.residue_type_set_for_pose().name_map("ILE")), 1, True)
		sg_pose.prepend_polymer_residue_before_seqpos(rosetta.core.conformation.ResidueFactory.create_residue(sg_pose.residue_type_set_for_pose().name_map("SER")), 1, True)
		no_mut_alignment=6
		#FIX THE NUMBERING ISSUES!!! SOME OF THESE MUTATIONS AREN'T THE RIGHT ONES!
		#if sg_pose.residue(no_mut_alignment-3)!="R":
		#	mutate_residue(sg_pose,no_mut_alignment-3,"R",5)
		if sg_pose.residue(no_mut_alignment+28)!="R":
			mutate_residue(sg_pose,no_mut_alignment+28,"R",5)
		if sg_pose.residue(no_mut_alignment+44)!="L":
			mutate_residue(sg_pose,no_mut_alignment+44,"L",5)
		print(f'{sg_pdb}: {sg_pose}')
		sg_pose.pdb_info(rosetta.core.pose.PDBInfo(sg_pose))
		sg_pose.pdb_info().name("sg")
		self.pmm.apply(sg_pose)
		sg_pose.dump_pdb(os.path.join(self.telsam_in_sgs_path,f'{sg_pdb}_with_linker.pdb'))
		last_size = -1
		while True:
			if os.path.exists(os.path.join(self.telsam_in_sgs_path,f'{sg_pdb}_with_linker.pdb')):
				size = os.path.getsize(os.path.join(self.telsam_in_sgs_path,f'{sg_pdb}_with_linker.pdb'))
				if size == last_size:
					break
				last_size = size
			time.sleep(0.01)
		self.add_CRYST1(os.path.join(self.telsam_in_sgs_path,f"{sg_pdb}_with_linker.pdb"),os.path.join(self.telsam_in_sgs_path,f"{sg_pdb}.pdb"))
		if os.path.exists(os.path.join(self.telsam_in_sgs_path,f'{sg_pdb}.pdb')):
			os.remove(os.path.join(self.telsam_in_sgs_path,f'{sg_pdb}.pdb'))
		if os.path.exists(os.path.join(self.telsam_in_sgs_path,f'{sg_pdb}.clean.pdb')):
			os.remove(os.path.join(self.telsam_in_sgs_path,f'{sg_pdb}.clean.pdb'))

	def get_furthest_x(self,pdb):
		furthest_x = 0
		with open(pdb, 'r') as file:
			lines = iter(file)
			for line in lines:
				if 'CRYST1' in line:
					p = re.compile(r'\d+\.\d+')
					a = float(p.search(line).group())
				if 'ATOM' in line:
					x_coord = float(line[31:39].strip())
					if x_coord>furthest_x:
						furthest_x = x_coord
		return furthest_x

	def fuse(self):
		"""This function creates a fusion between the requested TELSAM model and the client PDB."""
		print(f'Fusing {self.TELSAM_version} to {self.client_pdb} with hlx variant {self.linker_variant}.')
		try:
			self.TELSAM = pose_from_pdb(self.TELSAM_path)
			self.client_pose = Pose()
			if self.client_path is None:
				self.client_path = os.path.join(self.clients_path,f"{self.client_pdb}.pdb")
			client_clean_path = f"{os.path.splitext(self.client_path)[0]}.clean.pdb"
			client_lock_path = f"{os.path.splitext(self.client_path)[0]}.lock"
			with open(client_lock_path,"a") as lock_file:
				fcntl.flock(lock_file,fcntl.LOCK_EX)
				if not os.path.exists(self.client_path):
					url = f"https://files.rcsb.org/download/{self.client_pdb}.pdb"
					response = requests.get(url,headers=self.headers)
					response.raise_for_status()
					with tempfile.NamedTemporaryFile(mode="w",dir=self.clients_path,delete=False) as temp_file:
						temp_path = temp_file.name
						temp_file.write(response.text)
					try:
						os.replace(temp_path,self.client_path)
					finally:
						if os.path.exists(temp_path):
							os.remove(temp_path)
				if not os.path.exists(client_clean_path):
					with tempfile.TemporaryDirectory(prefix=f"{self.client_pdb}_",dir=self.clients_path) as client_workdir:
						client_working_path = os.path.join(client_workdir,f"{self.client_pdb}.pdb")
						shutil.copy2(self.client_path,client_working_path)
						cleanATOM(client_working_path)
						temporary_clean_path = os.path.join(client_workdir,f"{self.client_pdb}.clean.pdb")
						os.replace(temporary_clean_path,client_clean_path)
				temp_pose = pose_from_pdb(client_clean_path)
			
			if self.client_start_residue is None:
				#Extract first 4-aa helical region from target protein to fuse to TELSAM:
				dssp = Dssp(temp_pose)
				dssp.insert_ss_into_pose(temp_pose)
				ss_string = temp_pose.secstruct()
				first_helix = ss_string.find("HHHHH")
				append_subpose_to_pose(self.client_pose,temp_pose,temp_pose.chain_begin(1)+first_helix,temp_pose.chain_end(1))
			else:
				append_subpose_to_pose(self.client_pose,temp_pose,temp_pose.chain_begin(1)+self.client_start_residue-1,temp_pose.chain_end(1))
			client_start = self.client_pose.chain_begin(1)
			if self.client_pose.residue(client_start).has_variant_type(rosetta.core.chemical.LOWERTERM_TRUNC_VARIANT):
				rosetta.core.pose.remove_variant_type_from_pose_residue(
					self.client_pose,
					rosetta.core.chemical.LOWERTERM_TRUNC_VARIANT,
					client_start,
				)
			#Align the two helices:
			TELSAM_residues_to_superimpose = range(self.TELSAM.chain_end(1)-17+self.linker_variant,self.TELSAM.chain_end(1)-17+self.linker_variant+3)
			client_residues_to_superimpose = range(1,4)
			atom_map = AtomID_Map()
			initialize_atomid_map(atom_map, self.client_pose, AtomID())

			#Map CA atoms between residues
			for CR, TR in zip(client_residues_to_superimpose,TELSAM_residues_to_superimpose):
				client_atom = AtomID(self.client_pose.residue(CR).atom_index("CA"), CR)
				TELSAM_atom = AtomID(self.TELSAM.residue(TR).atom_index("CA"), TR)
				atom_map.set(client_atom,TELSAM_atom)
			superimpose_pose(self.client_pose,self.TELSAM,atom_map)

			#Clone TELSAM pose for fusion generation
			self.fusion = self.TELSAM.clone()

			#Delete overlap
			delete_region(self.fusion,self.fusion.chain_end(1)-17+self.linker_variant,self.fusion.chain_end(1))
			#Fuse
			append_pose_to_pose(self.fusion,self.client_pose,new_chain=False)
			self.fusion.conformation().declare_chemical_bond(self.fusion.chain_end(1)-self.client_pose.total_residue(),"C",self.fusion.chain_end(1)-self.client_pose.total_residue()+1,"N")
			self.add_coordinate_constraints(self.fusion)

			#Refine
			movemap = MoveMap()
			movemap.set_bb(False)
			movemap.set_chi(False)
			for i in range(77,self.fusion.chain_end(1)+1):
				movemap.set_bb(i, True)
				movemap.set_chi(i, True)
			#Refine gently
			self.min_mover.movemap(movemap)
			#self.packer.apply(self.fusion)
			self.min_mover.apply(self.fusion)
			self.relax.set_movemap(movemap)
			self.relax.apply(self.fusion)
			#print(f'Fusing TELSAM to {self.client_pdb}...')
			if not self.passes_fa_rep_filter(self.fusion):
				raise RuntimeError("Initial fusion rejected by the fa_rep filter")

			#Realign to SG_PDB at the polymer extension interface
			TELSAM_residues_to_superimpose = [2,30,31,32,34,53,57,62,65,69]
			atom_map = AtomID_Map()
			initialize_atomid_map(atom_map, self.TELSAM, AtomID())
			for R in (TELSAM_residues_to_superimpose):
				E_atom = AtomID(self.fusion.residue(R).atom_index("CA"), R)
				S_atom = AtomID(self.TELSAM.residue(R).atom_index("CA"), R)
				atom_map.set(E_atom,S_atom)
			superimpose_pose(self.TELSAM,self.fusion,atom_map)

			#Save so you can extract the furthest_x coordinate and refine correctly
			self.fusion_pdb = os.path.join(self.output_models_path,f'{self.TELSAM_version}-hlx{self.linker_variant}-{self.client_pdb}{self.job_suffix}.pdb')
			self.fusion.dump_pdb(self.fusion_pdb)
			self.add_CRYST1(self.fusion_pdb,self.TELSAM_path)
			self.furthest_x = self.get_furthest_x(self.fusion_pdb)

			#Filter:
			score = self.sf(self.fusion)
			if score<10000:
				#Record self.base score of linker variant:
				with open(self.scores_files[False],'a') as scores:
					scores.write(f'Linker file: {self.fusion_pdb}\n')
					scores.write(f'score: {score}\n')
					pdb_path = os.path.join(self.output_models_path,f'{self.TELSAM_version}-hlx{self.linker_variant}-{self.client_pdb}{self.job_suffix}.pdb')
					sequence = self.fusion.sequence()	
					with open (f'{pdb_path.removesuffix('.pdb')}.fasta', 'w') as f:
						f.write(">"+pdb_path+", score (REU): "+"{:.3e}".format(score)+"\n"+"HHHHHHHHHH"+str(sequence).strip('X'))
			self.fusion.pdb_info().name("Fusion")
			self.pmm.apply(self.fusion)
			#self.pmm.send_energy(self.fusion)

		except Exception as e:
			print(e,file=sys.stderr)
			sys.exit()

	def check_symm(self):
		#This function checks to see whether a pose created with Rosetta's symmetry tools matches
		#the PDB that generated its symmetry information when that pose has been made with its own
		#native client.
		pass

	def score_by_chain(self,pose):
		total = self.sf(pose)
		scores = {}
		fa_reps = {}
		fa_rep_weight = self.sf.get_weight(fa_rep)
		for chain in range(1, pose.num_chains() + 1):
			begin = pose.chain_begin(chain)
			end = pose.chain_end(chain)
			scores[chain] = sum(
				pose.energies().residue_total_energy(i)
				for i in range(begin, end + 1)
			)
			fa_reps[chain] = sum(
				pose.energies().residue_total_energies(i)[pyrosetta.rosetta.core.scoring.fa_rep]*fa_rep_weight
				for i in range(begin, end + 1)
			)
		return total, scores, fa_reps

	def determine_intra_polymer_energy_per_chain_from_pdb(self,pdb):
		"""Returns the energy of a single polymer by blowing up the unit cell in the non-polymer propagating directions
		before running SetupForSymmetryMover and then subtracting the energies of the two chains with the lowest fa_reps,
		which are theoretically the caps of the polymer (untested)."""
		rosetta.basic.options.set_real_option("cryst:interaction_shell",26.0)
		polymer_pdb = os.path.join(self.output_models_path,f'{self.client_pdb}-hlx{self.linker_variant}-{self.client_pdb}{self.job_suffix}_polymer.pdb')
		self.change_cell(pdb,polymer_pdb,wa=self.furthest_x*3,wb=self.furthest_x*3)
		poly_pose = pose_from_pdb(polymer_pdb)
		makesym = SetupForSymmetryMover("CRYST1")
		makesym.apply(poly_pose)
		self.interface_refine(poly_pose)
		poly_pose.pdb_info().name("polymer_")
		self.pmm.apply(poly_pose)
		energy, scores, fa_reps = self.score_by_chain(poly_pose)
		fa_reps_list = list(fa_reps.values())
		lowest_fa_rep = np.argmin(fa_reps_list)
		fa_reps_list.pop(lowest_fa_rep)
		second_lowest_fa_rep = np.argmin(fa_reps_list)
		if lowest_fa_rep<=second_lowest_fa_rep:
			second_lowest_fa_rep+=1
		energy_per_chain = (energy-scores[lowest_fa_rep]-scores[second_lowest_fa_rep])/(poly_pose.num_chains()-2)
		fa_rep_per_chain = (sum(fa_reps_list)-fa_reps_list[lowest_fa_rep]-fa_reps_list[second_lowest_fa_rep])/(poly_pose.num_chains()-2)
		rosetta.basic.options.set_real_option("cryst:interaction_shell",12.0)
		return energy_per_chain, fa_rep_per_chain

	###This is where I'm replacing the decision tree with Monte Carlo methodology.
	def monte_carlo_interface_minimization(self):
		"""monte_carlo_interface_minimization runs a Monte Carlo algorithm to change the degree of rotation of the pose\
		about the unit cell C-axis and to change the distance between subunits by altering the unit cell AB distance.\
		It does this semi-randomly, with a gaussian step in degree of rotation (centered around 0, st.dev of 10)\
		(many rotations can be tested, and they are tested widely, with little preference for one or another),\
		and a gaussian step in unit cell size (centered around -2.5, st. dev 10) (most attempts are to shrink the unit cell)\n
		Currently, the kT of this Monte Carlo method is set at 3.3. Notably, the method is not foolproof. If the lowest achievable energy is relatively\
		close to higher interfaced energies, you will not be able to isolate it. It is not unusual for the score to dip and rise continuously, unless\
		a clear energy well can be accessed and the gaussian steps and kT are small enough to limit the pose's movement to the inside of that energy well."""
		print(f'Beginning Monte-Carlo interface minimization')
		ucab = self.get_CRYST1(self.fusion_pdb)[0]
		symm_pose = None
		for u_sample in range(15):
			test_ucab = round(ucab + random.gauss(-5,5),3)
			ucab_pdb = os.path.join(self.output_models_path,f'{self.client_pdb}-hlx{self.linker_variant}-{self.client_pdb}_{test_ucab}{self.job_suffix}.pdb')
			self.change_cell(self.fusion_pdb,ucab_pdb,wa=test_ucab,wb=test_ucab)
			symm_pose = pose_from_pdb(ucab_pdb)
			makesym = SetupForSymmetryMover("CRYST1")
			makesym.apply(symm_pose)
			self.add_coordinate_constraints(symm_pose)
			deg = 0
			print(f'Refining interface for {ucab_pdb}:')
			starting_interface_energy, starting_interface_fa_rep = self.interface_refine(symm_pose) #this has to come before self.interfaced, because it changes self.interfaced based on whether the interface scoring works.
			if not self.passes_fa_rep_filter(symm_pose):
				ucab=ucab+3
				u_sample = u_sample-1
				symm_pose.pdb_info().name("failed_ucab_pose")
				self.pmm.apply(symm_pose)
				#self.pmm.send_energy(symm_pose)
				continue
			if self.interfaced:
				for d_sample in range(4):
					test_deg = deg + random.gauss(0,10)
					symm_pose = pose_from_pdb(ucab_pdb)
					symm_pose.pdb_info().name("pmm")
					self.rotate_pose(symm_pose,test_deg)
					makesym = SetupForSymmetryMover("CRYST1")
					makesym.apply(symm_pose)
					self.add_coordinate_constraints(symm_pose)
					interface_energy, interface_fa_rep = self.interface_refine(symm_pose)#this has to come before self.interfaced, because it changes self.interfaced based on whether the interface scoring works.
					if not self.passes_fa_rep_filter(symm_pose):
						symm_pose.pdb_info().name("failed_degree_pose")
						self.pmm.apply(symm_pose)
						#self.pmm.send_energy(symm_pose)
						d_sample = d_sample-1
						continue
					symm_pose.dump_pdb(os.path.join(self.output_models_path,f'{self.client_pdb}-hlx{self.linker_variant}-{self.client_pdb}_{test_ucab}_{test_deg}{self.job_suffix}_symmetric.pdb'))
					#print(f'Comparing native for {ucab_pdb}, {self.native_pdb_path}:')
					#self.compare_native(symm_pose=symm_pose)
					if self.interfaced:
						print(f'Interface successfully refined for {ucab_pdb}:')
						symm_pose.pdb_info().name("pmm")
						self.pmm.apply(symm_pose)
						#self.pmm.send_energy(symm_pose)
						delta_e = interface_energy - self.scores[self.interfaced]
						if delta_e<=0 or random.random()<math.exp(-delta_e/3.3):
							self.min_score_pdbs[self.interfaced] = os.path.join(self.output_models_path,f'{self.client_pdb}-hlx{self.linker_variant}-{self.client_pdb}_{test_ucab}_{test_deg}{self.job_suffix}.pdb')
							self.scores[self.interfaced] = interface_energy
							ucab = test_ucab
							deg = test_deg
							#RECORD FOR LATER
							self.interfaced_energies_vs_ucab_vs_deg['linker'].append(int(self.linker_variant))
							self.interfaced_energies_vs_ucab_vs_deg["ucab"].append(int(float(test_ucab)))
							self.interfaced_energies_vs_ucab_vs_deg["deg"].append(int(float(test_deg)))
							self.interfaced_energies_vs_ucab_vs_deg['energy'].append(float(interface_energy))
							#self.interfaced_energies_vs_ucab_vs_deg['fa_rep'].append(float(fa_rep))
							scores_file = self.scores_files[self.interfaced]
							with open(scores_file,'a') as scores:
								scores.write(f'{self.linker_variant}_{test_ucab}_{test_deg}\n')
								scores.write(f'Interface Energy: {interface_energy}\n')
					else:
						print(f'Interface refinement failed for {ucab_pdb}:')
						symm_pose.pdb_info().name("failed_interface_pose")
						self.pmm.apply(symm_pose)
						#self.pmm.send_energy(symm_pose)
						d_sample = d_sample-1
			else:
				u_sample = u_sample-1
		return symm_pose

	def exhaustive_search(self):
		ucab = self.get_CRYST1(self.fusion_pdb)[0]
		symm_pose = None
		start_poly_pose = pose_from_pdb(self.fusion_pdb)
		makesym = SetupForSymmetryMover("CRYST1")
		makesym.apply(start_poly_pose)
		#polymer_energy_per_chain, polymer_fa_rep_per_chain = self.determine_intra_polymer_energy_per_chain_from_pdb(self.fusion_pdb)
		self.add_coordinate_constraints(start_poly_pose)						
		starting_polymer_energy, starting_polymer_fa_rep = self.interface_refine(start_poly_pose)
		print(f'starting polymer energy: {starting_polymer_energy}')
		print(f'starting polymer fa_rep: {starting_polymer_fa_rep}')
		self.furthest_x = self.get_furthest_x(self.fusion_pdb)
		for ucab in range(round(self.furthest_x*1.5)+3,round(self.furthest_x*1.5)-3,-1):
			ucab_pdb = os.path.join(self.output_models_path,f'{self.client_pdb}-hlx{self.linker_variant}-{self.client_pdb}_{ucab}{self.job_suffix}.pdb')
			self.change_cell(self.fusion_pdb,ucab_pdb,wa=ucab,wb=ucab)
			symm_pose = pose_from_pdb(ucab_pdb)
			#for deg in range(-30,30):
			for deg in range(-5,5):
				rotated_pose = symm_pose.clone()
				self.rotate_pose(rotated_pose, deg)
				makesym = SetupForSymmetryMover("CRYST1")
				print(f'making symmetric with ucab {ucab}, deg {deg} {datetime.now().strftime("%H:%M:%S")}')
				makesym.apply(rotated_pose)
				print(f'adding constraints {datetime.now().strftime("%H:%M:%S")}')
				self.add_coordinate_constraints(rotated_pose)
				print(f'refining and scoring interface {datetime.now().strftime("%H:%M:%S")}')
				energy, fa_rep = self.interface_refine(rotated_pose)
				print(f'finished refining interface at {datetime.now().strftime("%H:%M:%S")}')
				d_energy = energy-starting_polymer_energy
				d_fa_rep = fa_rep-starting_polymer_fa_rep
				rotated_pose.dump_pdb(os.path.join(self.output_models_path,f'{self.TELSAM_version}-hlx{self.linker_variant}-{self.client_pdb}_{ucab}_{deg}{self.job_suffix}_symmetric.pdb'))
				#self.compare_native(rotated_pose=symm_pose)
				if self.interfaced:
					rotated_pose.pdb_info().name("pmm")
					self.pmm.apply(rotated_pose)
					#RECORD FOR LATER
					self.interfaced_energies_vs_ucab_vs_deg['linker'].append(int(self.linker_variant))
					self.interfaced_energies_vs_ucab_vs_deg["ucab"].append(int(float(ucab)))
					self.interfaced_energies_vs_ucab_vs_deg["deg"].append(int(float(deg)))
					self.interfaced_energies_vs_ucab_vs_deg['delta energy'].append(float(d_energy))
					self.interfaced_energies_vs_ucab_vs_deg['delta fa_rep'].append(float(d_fa_rep))
					scores_file = self.scores_files[self.interfaced]
					with open(scores_file,'a') as scores:
						scores.write(f'{self.linker_variant}_{ucab}_{deg}\n')
						scores.write(f'Interface energy minus initial polymer interface energy: {d_energy}\n')
		self.chart(self.linker_variant)

	def picker(self):
		symm_pose = None
		start_poly_pose = pose_from_pdb(self.fusion_pdb)
		makesym = SetupForSymmetryMover("CRYST1")
		makesym.apply(start_poly_pose)
		#polymer_energy_per_chain, polymer_fa_rep_per_chain = self.determine_intra_polymer_energy_per_chain_from_pdb(self.fusion_pdb)
		self.add_coordinate_constraints(start_poly_pose)						
		starting_polymer_energy, starting_polymer_fa_rep = self.interface_refine(start_poly_pose)
		print(f'starting polymer energy: {starting_polymer_energy}')
		print(f'starting polymer fa_rep: {starting_polymer_fa_rep}')
		for ucab in range(self.unit_cell_ab_start,self.unit_cell_ab_end):
			ucab_pdb = os.path.join(self.output_models_path,f'{self.client_pdb}-hlx{self.linker_variant}-{self.client_pdb}_{ucab}{self.job_suffix}.pdb')
			self.change_cell(self.fusion_pdb,ucab_pdb,wa=ucab,wb=ucab)
			symm_pose = pose_from_pdb(ucab_pdb)
			#for deg in range(-30,30):
			for deg in range(self.degree_rotation_start,self.degree_rotation_end):
				rotated_pose = symm_pose.clone()
				self.rotate_pose(rotated_pose, deg)
				makesym = SetupForSymmetryMover("CRYST1")
				print(f'making symmetric with ucab {ucab}, deg {deg} {datetime.now().strftime("%H:%M:%S")}')
				makesym.apply(rotated_pose)
				print(f'adding constraints {datetime.now().strftime("%H:%M:%S")}')
				self.add_coordinate_constraints(rotated_pose)
				print(f'refining and scoring interface {datetime.now().strftime("%H:%M:%S")}')
				energy, fa_rep = self.interface_refine(rotated_pose)
				print(f'finished refining interface at {datetime.now().strftime("%H:%M:%S")}')
				d_energy = energy-starting_polymer_energy
				d_fa_rep = fa_rep-starting_polymer_fa_rep
				rotated_pose.dump_pdb(os.path.join(self.output_models_path,f'{self.TELSAM_version}-hlx{self.linker_variant}-{self.client_pdb}_{ucab}_{deg}{self.job_suffix}_symmetric.pdb'))
				#self.compare_native(rotated_pose=symm_pose)
				if self.interfaced:
					rotated_pose.pdb_info().name("pmm")
					self.pmm.apply(rotated_pose)
					#RECORD FOR LATER
					self.interfaced_energies_vs_ucab_vs_deg['linker'].append(int(self.linker_variant))
					self.interfaced_energies_vs_ucab_vs_deg["ucab"].append(int(float(ucab)))
					self.interfaced_energies_vs_ucab_vs_deg["deg"].append(int(float(deg)))
					self.interfaced_energies_vs_ucab_vs_deg['delta energy'].append(float(d_energy))
					self.interfaced_energies_vs_ucab_vs_deg['delta fa_rep'].append(float(d_fa_rep))
					scores_file = self.scores_files[self.interfaced]
					with open(scores_file,'a') as scores:
						scores.write(f'{self.linker_variant}_{ucab}_{deg}\n')
						scores.write(f'Interface energy minus initial polymer interface energy: {d_energy}\n')
		self.chart(self.linker_variant)

	def re_test(self):
		"""This function is intended to re-test a previously generated or experimentally validated pose."""
		if self.native_pdb is None:
			print("No PDB provided for re-testing.")
			return
		#later on, this will accept a test_PDB, rather than a native_pdb
		url = f"https://files.rcsb.org/download/{self.native_pdb}.pdb"
		pdb_text = requests.get(url,headers=self.headers).text
		with open(os.path.join(self.input_models_path,f"{self.native_pdb}.pdb"),"w") as file:
			file.write(pdb_text)
		cleanATOM(os.path.join(self.input_models_path,f"{self.native_pdb}.pdb"))
		self.add_CRYST1(os.path.join(self.input_models_path,f"{self.native_pdb}.clean.pdb"),os.path.join(self.input_models_path,f"{self.native_pdb}.pdb"))
		symm_pose = pose_from_file(os.path.join(self.input_models_path,f"{self.native_pdb}.clean.pdb"))
		os.remove(os.path.join(self.input_models_path,f"{self.native_pdb}.pdb"))
		os.remove(os.path.join(self.input_models_path,f"{self.native_pdb}.clean.pdb"))
		print(f'Re-test results for {self.native_pdb}:')
		print(f"Buried unsatisfied polars: {BuriedUnsatHbondFilter().report_sm(symm_pose)}")
		print(f'Total SASA: {TotalSasaFilter().report_sm(symm_pose)}')
		makesym = SetupForSymmetryMover("CRYST1")
		makesym.apply(symm_pose)
		#self.add_coordinate_constraints(symm_pose)
		print(f'Re-test results for symmetrized {self.native_pdb}:')
		print(f'Shape complementarity: {ShapeComplementarityFilter().report_sm(symm_pose)}')
		print(f"Buried unsatisfied interfacial polars: {BuriedUnsatHbondFilter().report_sm(symm_pose)}")
		print(f'Total SASA: {TotalSasaFilter().report_sm(symm_pose)}')
		print(f'Interface SASA: {InterfaceSasaFilter().report_sm(symm_pose)}')
		self.compare_native(symm_pose)
		if self.interfaced:
			symm_pose.pdb_info().name("pmm")
			self.pmm.apply(symm_pose)
		if not self.passes_fa_rep_filter(symm_pose):
			symm_pose.pdb_info().name("failed_degree_pose")
			self.pmm.apply(symm_pose)
		
	def compare_native(self, symm_pose):
		if self.native_pdb is None:
			print("No native PDB provided for comparison.")
			return
		url = f"https://files.rcsb.org/download/{self.native_pdb}.pdb"
		pdb_text = requests.get(url,headers=self.headers).text
		with open(os.path.join(self.input_models_path,f"{self.native_pdb}.pdb"),"w") as file:
			file.write(pdb_text)
		cleanATOM(os.path.join(self.input_models_path,f"{self.native_pdb}.pdb"))
		native_pose = pose_from_file(os.path.join(self.input_models_path,f"{self.native_pdb}.clean.pdb"))
		os.remove(os.path.join(self.input_models_path,f"{self.native_pdb}.pdb"))
		os.remove(os.path.join(self.input_models_path,f"{self.native_pdb}.clean.pdb"))
		rmsd = CA_rmsd(native_pose, symm_pose)
		print(f"RMSD to native structure: {rmsd}")

def main():
	TELSetta1 = TELSetta()
	#TELSetta1.re_test()
	if TELSetta1.client_pdb!=None and TELSetta1.fusion_pdb==None and TELSetta1.custom==False:
		TELSetta1.fuse()
		if TELSetta1.exhaustive==True:
			TELSetta1.exhaustive_search()
		elif bool(TELSetta1.unit_cell_ab==None and TELSetta1.degree_rotation==None and TELSetta1.unit_cell_ab_start==None and TELSetta1.unit_cell_ab_end==None and TELSetta1.degree_rotation_start==None and TELSetta1.degree_rotation_end==None) or TELSetta1.optimize==True:
			TELSetta1.monte_carlo_interface_minimization()
		elif (TELSetta1.unit_cell_ab!=None or (TELSetta1.unit_cell_ab_start!=None and TELSetta1.unit_cell_ab_end!=None)) and (TELSetta1.degree_rotation!=None or (TELSetta1.degree_rotation_start!=None and TELSetta1.degree_rotation_end!=None)) and TELSetta1.optimize==False:
			TELSetta1.picker()
		else:
			print(f"Not enough arguments were provided to pick a specific TELSAM--fusion variant to model.")
	else:
		print(f"You didn't pass any client proteins to fuse to TELSAM.")

main()