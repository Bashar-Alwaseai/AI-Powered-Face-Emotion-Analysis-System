from database.models import AnalysisResult
from collections import Counter
import json


class DataAnalyzer:
    @staticmethod
    def get_overall_statistics():
        results = AnalysisResult.query.all()
        if not results:
            return {'total_analyses': 0, 'message': 'لا توجد تحليلات بعد'}

        total_faces = sum(r.total_faces for r in results)
        avg_acceptance = sum(r.acceptance_rate for r in results) / len(results)

        return {
            'total_analyses': len(results),
            'total_faces_detected': total_faces,
            'avg_acceptance_rate': round(avg_acceptance, 2),
            'recent_analyses': len([r for r in results[-5:]])
        }