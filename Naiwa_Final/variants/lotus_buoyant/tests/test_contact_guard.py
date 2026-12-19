"""Regression tests using small, analytical contacts. No external solver."""
import sys
from pathlib import Path

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from dynamics import contact_guard as guard
from dynamics.support_search import library, array, ScanTree, SurfaceBounds


class NarrowPhaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.native = library(build=True)

    def test_rolling_vertex_on_slanted_plane(self):
        # The middle point falls inside a grid cell. Both of the other
        # candidates have smaller z but larger signed distances.
        ix, iy, iz = np.indices((4,5,3))
        grid = (iz-.5*ix-.25*iy).astype(np.float32)
        scan = np.array([[.1,.2,.4],[2.7,3.6,1.5],[.3,.5,.7]])
        toy = SimpleNamespace(p=np.zeros(3),rot=np.eye(3),leaf_shell_vertices=scan)
        def sample(cut):
            return guard.nearest_torso_sample(toy,np.eye(3),np.zeros(3),grid,np.zeros(3),1.,cut)
        np.testing.assert_array_equal(sample(0.),scan[1])
        self.assertIsNone(sample(-.8))
        toy.p[0]=10.
        self.assertIsNone(sample(1.))
        with self.assertRaises(ValueError):
            guard.nearest_torso_sample(toy,np.eye(3),toy.p,grid,np.zeros(2),1.,1.)

    def test_edge_crossing_between_vertices(self):
        # None of the long toy triangle's vertices projects inside the blade.
        # Clipping finds an edge crossing where x=.5 and z=-.10.
        scan=array([[-1.,.5,.05],[2.,.5,-.25],[2.,.8,.02]])
        blade=array([[0,0,0],[1,0,0],[0,1,0]])
        triangles=np.array([[0,1,2]],np.int32)
        tiles=np.array([[0,-1]],np.int32)
        def query(faces):
            return self.native.blade_scan_gap(scan,3,triangles,1,blade,3,faces,1,
                                              tiles,1,1,2,array([0]),array([-2,-2]),5.,.2)
        self.assertAlmostEqual(query(triangles),-.10,places=11)
        self.assertAlmostEqual(query(np.array([[2,1,0]],np.int32)),-.10,places=11)
        scan[:,2]+=.35
        self.assertEqual(query(triangles),.2)
        scan[:,2]-=.35
        self.assertTrue(np.isnan(query(np.array([[0,2,3]],np.int32))))

    def test_trim_to_real_glass_rim(self):
        scan=array([[0,.1,-1],[.4,.2,1],[.1,1,0]])
        edges=np.array([[0,1],[1,2],[0,2]])
        with patch.object(guard,'scan_edges',return_value=edges):
            clip=guard.submerged_vertices(scan,0.)
            self.assertAlmostEqual(float(clip[:,0].max()),.2)
            self.assertEqual(float(clip[:,2].max()),0.)
            self.assertEqual(len(guard.submerged_vertices(scan,-2.)),0)
            np.testing.assert_equal(guard.submerged_vertices(scan,2.),scan)

    def test_boundaries_brute_and_indexed(self):
        rng=np.random.default_rng(814)
        field=SurfaceBounds(rng.random((41,29)),np.array([-2.,-1.]),.075)
        tree=ScanTree(rng.uniform(-1.,1.,(2801,3)))
        for angle in (.1,.65,1.63):
            c,s=np.cos(angle),np.sin(angle)
            R=np.array([[c,0,-s],[0,1,0],[s,0,c]])
            for center in ([-.2,0.,.1],[-2.,-.96,.3],[5.,1.,0.]):
                ref=tree.query(field,R,center,.74,'numpy')
                for method in ('brute','bvh'):
                    row=tree.query(field,R,center,.74,method)
                    self.assertEqual(row[1:4],ref[1:4])
                    self.assertAlmostEqual(row[0],ref[0],places=11)

    def test_malformed_inputs_are_rejected(self):
        for pts in [[],np.ones((1,4)),np.array([[0.,np.nan,1.]])]:
            with self.assertRaises(ValueError):
                ScanTree(pts)
        tree=ScanTree([[1.,2.,.1]])
        for spacing in [0.,np.inf,-1.,np.nan]:
            with self.assertRaises(ValueError):
                SurfaceBounds(np.ones((4,4)),[0,0],spacing)
        field=SurfaceBounds(np.ones((4,4)),[0,0],1.,make_tiles=False)
        with self.assertRaises(ValueError):
            tree.query(field,np.eye(3),np.zeros(3),.4,'bvh')
        with self.assertRaises(ValueError):
            tree.query(field,np.eye(2),np.zeros(3),.4,'brute')
        with self.assertRaises(ValueError):
            tree.query(field,np.eye(3),np.zeros(2),.4,'brute')


if __name__=='__main__':
    unittest.main()
