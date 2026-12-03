import copy
import pickle
import unittest
from services.road_survey_service import RegionCounter

class DirectedLineTests(unittest.TestCase):
    def counter(self, arrow=None):
        return RegionCounter({'主路': {'mode':'line','polygon':[[0,0],[1,0],[1,1],[0,1]],'line':[[0,.5],[1,.5]],'arrow':arrow or [[.5,.2],[.5,.8]]}}, {'car':'小客车'})
    def frame(self,c,x,y,t,tid=1):
        return c.consume([[x-5,y-10,x+5,y,tid,.9,0]],100,100,t,{0:'car'})
    def test_wait_on_line_then_cross_and_checkpoint(self):
        c=self.counter()
        self.assertEqual(self.frame(c,50,40,0),[])
        self.assertEqual(self.frame(c,50,50,.2),[])
        c=pickle.loads(pickle.dumps(c))
        self.assertEqual(self.frame(c,50,50,.4),[])
        events=self.frame(c,50,60,.6)
        self.assertEqual(len(events),1)
        self.assertAlmostEqual(events[0]['second'],.3)
        self.assertEqual(self.frame(c,50,40,.8),[])
        self.assertEqual(self.frame(c,50,60,1),[])
    def test_reverse_parallel_motion_and_finite_segment(self):
        c=self.counter([[.9,.2],[.1,.8]])
        self.frame(c,20,40,0)
        self.assertEqual(len(self.frame(c,80,60,.2)),1) # direction is line side, not dot product
        self.frame(c,50,60,.3,2)
        self.assertEqual(self.frame(c,50,40,.4,2),[])
        self.frame(c,150,40,.5,3)
        self.assertEqual(self.frame(c,150,60,.6,3),[])
    def test_no_count_birth_on_line_jitter_or_long_gap(self):
        c=self.counter()
        for t,y in enumerate([50,50.05,49.95,60]):
            self.assertEqual(self.frame(c,50,y,t*.1),[])
        self.frame(c,50,40,1,2)
        self.assertEqual(self.frame(c,50,60,4,2),[])

if __name__=='__main__': unittest.main()
