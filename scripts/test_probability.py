import unittest
from itertools import combinations
from probability import *

DATA=Path(__file__).resolve().parents[1]/'data'

class ProbabilityTests(unittest.TestCase):
    def test_exact_marginals(self):
        w=np.array([[.72,1.35,1.,.98,.77,.83,1.1]])
        for m in (1,5):
            q,z=distribution(w,m)
            expected=np.zeros(7)
            for a in combinations(range(7),m):
                expected[list(a)]+=np.prod(w[0,list(a)])/z[0]
            np.testing.assert_allclose(q[0],expected)
            self.assertAlmostEqual(float(q.sum()),m)

    def test_forecast_precedes_draw(self):
        rows=load(DATA,'powerball')[:60]
        for bonus,n in [(True,26),(False,69)]:
            before,p=replay(rows[:-1],rows[-1][0],n,bonus)
            after,_=replay(rows,rows[-1][0]+timedelta(days=3),n,bonus)
            np.testing.assert_allclose(before,after[:-1])
            actual=[rows[-1][2]] if bonus else rows[-1][1]
            truth=np.isin(np.arange(1,n+1),actual)
            self.assertAlmostEqual(after[-1,0],float(np.sum((truth-len(actual)/n)**2-(truth-p)**2)))
            self.assertAlmostEqual(sum(p),len(actual))
            self.assertGreater(min(p),0)

    def test_freeze_score_and_cutoff(self):
        from unittest.mock import patch
        rows=load(DATA,'megamillions')[:70]
        day=rows[-1][0]
        when=datetime(day.year,day.month,day.day,12,tzinfo=PACIFIC)
        book={}
        with patch('probability.load',return_value=rows[:-1]):
            g=evaluate(DATA,'megamillions',when,book)
            self.assertEqual(str(day),g['target'])
            self.assertEqual(g,evaluate(DATA,'megamillions',when+timedelta(hours=1),book))
            self.assertNotEqual(str(day),evaluate(DATA,'megamillions',when+timedelta(hours=5),{})['target'])
        with patch('probability.load',return_value=rows):
            new=evaluate(DATA,'megamillions',when+timedelta(days=1),book)
            self.assertEqual(new['live'],1)
            self.assertEqual(new['hits'],len(set(rows[-1][1])&set(g['ticket']['main']['pick'])))
            self.assertEqual(new['bonus'],int(rows[-1][2] in g['ticket']['extra']['pick']))
            self.assertEqual(new,evaluate(DATA,'megamillions',when+timedelta(days=1),book))

    def test_archives(self):
        for key in ['fantasy5','megamillions']:
            rows=load(DATA,key)
            days=GAMES[key][3]
            for a,b in zip(rows,rows[1:]):
                if str(b[0])>'2026-12-15': break
                d=a[0]+timedelta(days=1)
                while d.weekday() not in days: d+=timedelta(days=1)
                self.assertEqual(d,b[0])

    def test_tie_average(self):
        # All numbers 6..39 tie for five places, three winning numbers among them.
        rows=[(date(2026,1,1),[1,2,3,4,5],0)]*40+[(date(2026,1,2),[1,2,6,7,8],0)]
        self.assertAlmostEqual(ties(rows)['mean'],round(15/34,2))
if __name__=='__main__':
    unittest.main()
