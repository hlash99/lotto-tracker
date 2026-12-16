import unittest, tempfile, shutil
from research import *

class ResearchTests(unittest.TestCase):
    def test_null_evidence(self):
        for _,n,*rest in GAMES.values():
            expected=sum(hypergeom.pmf(k,n,5,5)*evidence(n,k,1) for k in range(6))
            self.assertAlmostEqual(expected,1)
    def test_no_lookahead(self):
        rows=history(Path(__file__).resolve().parents[1]/'data','powerball')
        target=rows[40][0]
        a=next(predict('powerball',rows[:40],target))
        b=next(predict('powerball',rows,target+timedelta(days=10)))
        self.assertEqual(a,b)
    def test_lock_and_score(self):
        with tempfile.TemporaryDirectory() as t:
            data=Path(t)
            for path in (Path(__file__).resolve().parents[1]/'data').glob('*.csv'):
                if path.name.startswith('ca_prizes_') or path.stem in ('drawn_order','superlotto_results'):
                    shutil.copy(path,data)
            rows=history(data,'fantasy5')
            d=rows[-1][0]
            when=datetime(d.year,d.month,d.day,10,tzinfo=PACIFIC)
            p=data/'ca_prizes_fantasy5.csv'
            full=p.read_text()
            p.write_text('\n'.join(full.strip().splitlines()[:-1])+'\n')
            ledger={}
            first=evaluate(data,'fantasy5',when,ledger)
            self.assertEqual(first['live'],0)
            self.assertEqual(first['next'],str(d))
            self.assertLessEqual(sum(v<=31 for v in first['screened']),3)
            again=evaluate(data,'fantasy5',when+timedelta(hours=1),ledger)
            self.assertEqual(first,again)
            self.assertNotEqual(evaluate(data,'fantasy5',when+timedelta(hours=7),{},)['next'],str(d))
            p.write_text(full)
            later=evaluate(data,'fantasy5',when+timedelta(days=1),ledger)
            self.assertEqual(later['live'],1)
            for m,old in zip(later['models'],first['models']):
                self.assertEqual(m['hits'],len(set(old['pick'])&set(rows[-1][1])))
            self.assertEqual(later,evaluate(data,'fantasy5',when+timedelta(days=1),ledger))
if __name__=='__main__':
    unittest.main()
