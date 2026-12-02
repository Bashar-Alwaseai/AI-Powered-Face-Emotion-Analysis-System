document.addEventListener('DOMContentLoaded', function() {
    const uploadForm = document.getElementById('uploadForm');
    const analyzeBtn = document.getElementById('analyzeBtn');
    const spinner = document.getElementById('spinner');
    const resultsSection = document.getElementById('resultsSection');
    const resultsContent = document.getElementById('resultsContent');
    const videoFile = document.getElementById('videoFile');

    uploadForm.addEventListener('submit', async function(e) {
        e.preventDefault();

        const file = videoFile.files[0];
        if (!file) return;

        // Loading state
        analyzeBtn.disabled = true;
        spinner.classList.remove('d-none');
        analyzeBtn.innerHTML = '<span class="spinner-border spinner-border-sm me-2"></span>جاري التحليل...';
        resultsSection.style.display = 'none';

        const formData = new FormData();
        formData.append('video', file);

        try {
            const response = await fetch('/upload', {
                method: 'POST',
                body: formData
            });

            const data = await response.json();

            if (data.success) {
                showResults(data.results, data.analysis_id);
            } else {
                showError(data.error);
            }
        } catch (error) {
            showError('حدث خطأ في الاتصال: ' + error.message);
        } finally {
            // Reset form
            analyzeBtn.disabled = false;
            spinner.classList.add('d-none');
            analyzeBtn.innerHTML = '<i class="fas fa-play"></i> بدء التحليل المتقدم';
            uploadForm.reset();
        }
    });

    function showResults(results, analysisId) {
        resultsSection.style.display = 'block';
        resultsContent.innerHTML = `
            <div class="card shadow-lg border-0">
                <div class="card-header bg-primary text-white text-center py-4">
                    <h2 class="mb-0"><i class="fas fa-check-circle"></i> تم التحليل بنجاح!</h2>
                    <small class="opacity-75">رقم التحليل: #${analysisId}</small>
                </div>
                <div class="card-body p-5">
                    <div class="row g-4 mb-5">
                        <div class="col-md-4">
                            <div class="stats-card text-center p-4 rounded-3 acceptance-${getAcceptanceLevel(results.acceptance_rate)}">
                                <div class="stats-number">${results.acceptance_rate}%</div>
                                <div class="h5 text-white-50">نسبة القبول</div>
                            </div>
                        </div>
                        <div class="col-md-4">
                            <div class="stats-card text-center p-4 rounded-3" style="background: linear-gradient(135deg, #ffecd2 0%, #fcb69f 100%);">
                                <div class="stats-number">${results.total_faces}</div>
                                <div class="h5 text-muted">عدد الوجوه</div>
                            </div>
                        </div>
                        <div class="col-md-4">
                            <div class="stats-card text-center p-4 rounded-3" style="background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%);">
                                <div class="stats-number">${results.processing_time}s</div>
                                <div class="h5 text-muted">وقت المعالجة</div>
                            </div>
                        </div>
                    </div>

                    <div class="row g-4">
                        <div class="col-md-6">
                            <h4 class="mb-3"><i class="fas fa-chart-pie text-primary"></i> توزيع العواطف</h4>
                            <div class="row g-3">
                                ${Object.entries(results.percentages).map(([emotion, percent]) => `
                                    <div class="col-12">
                                        <div class="d-flex align-items-center p-3 rounded-3" style="background: rgba(255,255,255,0.7);">
                                            <div class="flex-grow-1">
                                                <div class="d-flex justify-content-between align-items-center mb-1">
                                                    <span class="fw-bold">${emotion}</span>
                                                    <span class="badge emotion-${emotion.toLowerCase().replace(' ', '-')}">${percent}%</span>
                                                </div>
                                                <div class="progress" style="height: 12px;">
                                                    <div class="progress-bar" style="width: ${percent}%"></div>
                                                </div>
                                            </div>
                                        </div>
                                    </div>
                                `).join('')}
                            </div>
                        </div>
                        <div class="col-md-6">
                            <h4 class="mb-3"><i class="fas fa-list text-primary"></i> آخر الوجوه المُحللة</h4>
                            <div class="list-group list-group-flush">
                                ${results.frame_faces.slice(0, 10).map(face => `
                                    <div class="list-group-item px-0 border-0 py-3">
                                        <div class="d-flex align-items-center">
                                            <div class="flex-shrink-0">
                                                <div class="rounded-circle bg-primary text-white d-flex align-items-center justify-content-center"
                                                     style="width: 50px; height: 50px;">
                                                    ${face.emotion.charAt(0)}
                                                </div>
                                            </div>
                                            <div class="flex-grow-1 ms-3">
                                                <div class="fw-bold">${face.emotion}</div>
                                                <small class="text-muted">ثقة: ${Math.round(face.confidence_score * 100)}%</small>
                                            </div>
                                        </div>
                                    </div>
                                `).join('') || '<div class="text-center text-muted py-4">لا توجد وجوه مُحللة</div>'}
                            </div>
                        </div>
                    </div>

                    <div class="text-center mt-5">
                        <a href="/results/${analysisId}" class="btn btn-outline-primary btn-lg px-5">
                            <i class="fas fa-eye"></i> عرض التفاصيل الكاملة
                        </a>
                        <a href="/" class="btn btn-primary btn-lg px-5 ms-3">
                            <i class="fas fa-plus"></i> تحليل فيديو جديد
                        </a>
                    </div>
                </div>
            </div>
        `;
    }

    function showError(message) {
        resultsContent.innerHTML = `
            <div class="alert alert-danger text-center py-5">
                <i class="fas fa-exclamation-triangle fa-3x mb-3"></i>
                <h4>حدث خطأ</h4>
                <p>${message}</p>
                <button class="btn btn-outline-danger" onclick="location.reload()">إعادة المحاولة</button>
            </div>
        `;
        resultsSection.style.display = 'block';
    }

    function getAcceptanceLevel(rate) {
        if (rate >= 70) return 'high';
        if (rate >= 40) return 'medium';
        return 'low';
    }
});