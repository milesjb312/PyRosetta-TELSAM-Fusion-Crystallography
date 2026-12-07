"""
This program is a stripped-down version of TELSetta. It should do the following in chronological order.
Any indented bullet should not be done, but should be done in the full version of TELSetta:
1) Creates a pose from a user-provided PDB {pose_from_pdb} that includes a TELSAM fusion construct.
    a) Ensures that the TELSAM module is constructed properly (gets rid of any noncanonical mutations)
2) Places restraints on the pose so the TELSAM can't move very much and the client can still move (this is necessary to preserve
the utility of TELSAM. If we assume the models we put in are already good, what's the point of crystallography?)
3) FastRelaxes the pose.
4) Creates a symmetric pose with a unit cell that is massively stretched in the a and b directions, which negates any inter-polymer
energy contributions by not generating more than one polymer and which should thus provide just the intra-polymer score.
5) FastRelaxes the symmetric pose.
6) Makes an asymmetric copy of the pose and scores it.
7) Subtracts the contributions of the two chains with the lowest fa-rep and fa-atr (which should be the caps of the polymer).
8) Divides the new score by the number of chains to obtain the normalized intra-polymer score.
9) Shrinks the unit cell a and b sizes by 1 angstrom steps and repeats steps 4-7, subtracting from each subsequent score the 
initial score (thus returning only the inter-polymer score, in theory)
10) Once a sufficiently large fa-rep has been achieved that you can assume polymer-polymer contact, re-run at 0.1 angstrom steps in
the one angstrom that scored best.
"""
import sys
import subprocess
import requests
import os
import getopt
import re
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
from pyrosetta.rosetta.core.select.residue_selector import ChainSelector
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
pyrosetta.init("-crystal_refine -cryst::refinable_lattice -mute all")
rosetta.basic.options.set_real_option("cryst:interaction_shell",12.0)

class TELSetta:
    def __init__(self):
        #Protein-insensitive Python and PyRosetta setup:
        self.base = os.path.join(os.path.dirname(__file__),str(self.linker_variant))
        os.makedirs(self.base,exist_ok=True)
        self.sf = get_score_function()
        self.sf.set_weight(rosetta.core.scoring.coordinate_constraint, 1.0)
        self.sf.set_weight(rosetta.core.scoring.atom_pair_constraint, 1.0)
        self.relax = FastRelax()
        self.relax.set_scorefxn(self.sf)
        tf = TaskFactory()
        tf.push_back(InitializeFromCommandline())
        tf.push_back(RestrictToRepacking())
        self.packer = PackRotamersMover(self.sf)
        self.packer.task_factory(tf)
        self.min_mover = MinMover()
        self.min_mover.score_function(self.sf)
        self.min_mover.min_type("lbfgs_armijo_nonmonotone")
        makesym= SetupForSymmetryMover("CRYST1")
        self.pmm = PyMOLMover()
        self.pmm.keep_history(True)
        pose = pose_from_file(os.path.join(self.base,f'RV1_refine_78.pdb'))
        pose.pdb_info().name("pmm")
        self.pmm.apply(pose)