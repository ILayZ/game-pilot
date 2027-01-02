"""Public development fixtures only, not the independent BZ benchmark."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from bot.gp12_candidate import Candidate


def scene(seed):
    rng = np.random.default_rng(seed)
    im = np.full((360,576), 46, np.uint8)
    for _ in range(160):
        x,y = int(rng.integers(10,566)), int(rng.integers(10,350))
        cv2.circle(im,(x,y),int(rng.integers(2,10)),int(rng.integers(90,255)),-1)
        cv2.line(im,(x,y),(min(575,x+int(rng.integers(4,17))),min(359,y+7)),220,1)
    return im


class CandidateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)
        cls.a,cls.b=scene(21),scene(22)
        cls.foreground=scene(23)

    def test_exact_and_shifted_anchor(self):
        c=Candidate((self.a,self.b))
        fix=c.step(self.a,0.,[],[0,1])
        self.assertIsNotNone(fix)
        self.assertEqual(fix.node,0)
        self.assertGreaterEqual(fix.points,14)
        self.assertAlmostEqual(fix.error,0.,delta=.5)
        self.assertAlmostEqual(fix.scale,1.,delta=.05)
        moved=cv2.warpAffine(self.a,np.float32([[1,0,15],[0,1,0]]),(576,360))
        fix=c.step(moved,.2,[],[0,1])
        self.assertIsNotNone(fix)
        self.assertEqual(fix.node,0)
        self.assertGreater(fix.error,1.)
        self.assertLess(fix.error,4.)
        self.assertAlmostEqual(fix.scale,1.,delta=.1)

    def test_moving_foreground_mask_and_age(self):
        c=Candidate((self.a,self.b))
        moved=self.a.copy()
        moved[100:250,100:330]=self.foreground[100:250,100:330]
        fix=c.step(moved,.2,[(100,100,330,250,.1)],[0,1])
        self.assertIsNotNone(fix)
        self.assertEqual(fix.node,0)
        # Observe actual mask, hence cannot pass by ignoring boxes.
        with patch.object(c,"_features",wraps=c._features) as f:
            c.step(moved,.3,[(100,100,330,250,.1)],[0,1])
            self.assertEqual(f.call_args.args[1][150,150],0)
            c.step(moved,1.,[(100,100,330,250,.1),(100,100,330,250,1.1)],[0,1])
            self.assertEqual(f.call_args.args[1][150,150],255)

    def test_false_match_rejection_and_reacquisition(self):
        c=Candidate((self.a,self.b))
        self.assertIsNone(c.step(np.zeros_like(self.a),0.,[],[0,1]))
        self.assertIsNone(c.step(self.foreground,.2,[],[0,1]))
        self.assertIsNone(c.step(self.a,.4,[],[1]))
        self.assertEqual(c.step(self.a,.6,[],[0]).node,0)

    def test_full_mask_and_ambiguous_duplicates(self):
        c=Candidate((self.a,self.a.copy()))
        self.assertIsNone(c.step(self.a,0.,[],[0,1]))
        self.assertIsNone(c.step(self.a,.2,[(0,0,576,360,.2)],[0]))
        self.assertEqual(c.step(self.a,.8,[(0,0,576,360,.2)],[0]).node,0)

    def test_invalid_inputs(self):
        c=Candidate((self.a,self.b))
        for gray,t,boxes,span in [(self.a,0,[],[]),(self.a,0,[],[2]),(self.a,0,[],[True]),
               (self.a,0,[(1,2,3,4)], [0]),(self.a,0,[(0,0,float("nan"),10,0)],[0]),
               (self.a,0,[(30,30,10,10,0)],[0]),(self.a,float("nan"),[],[0]),
               (self.a.astype(float),0,[],[0])]:
            self.assertIsNone(c.step(gray,t,boxes,span))
        self.assertEqual(c.step(self.a,1.,[],[0]).node,0)
        self.assertIsNone(c.step(self.a,.5,[],[0]))

    def test_ui_masks_and_anchors_immutable(self):
        c=Candidate((self.a,self.b),ignore=((0,0,.2,.2),),messages=((.8,.8,1,1),))
        before=self.a.copy()
        with patch.object(c,"_features",wraps=c._features) as f:
            c.step(self.a,0.,[],[0])
            mask=f.call_args.args[1]
            self.assertEqual(mask[10,10],0)
            self.assertEqual(mask[-10,-10],0)
        np.testing.assert_array_equal(before,self.a)

    def test_concentrated_features_rejected(self):
        a=np.full((360,576),46,np.uint8)
        a[130:200,200:280]=self.a[130:200,200:280]
        c=Candidate((a,))
        self.assertIsNone(c.step(a,0.,[],[0]))


if __name__=="__main__":
    unittest.main()
