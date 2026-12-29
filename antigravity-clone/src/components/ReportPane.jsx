import { useState } from 'react'
import { evaluateVivaAnswer, getVivaQuestion } from '../utils/api'
import './ReportPane.css'

export default function ReportPane({ sessionReport, onClose }) {
  const [practiceTopic, setPracticeTopic] = useState('')
  const [practiceQ, setPracticeQ] = useState(null)
  const [practiceAnswer, setPracticeAnswer] = useState('')
  const [practiceEval, setPracticeEval] = useState(null)
  const [practiceLoading, setPracticeLoading] = useState(false)
  const [practiceError, setPracticeError] = useState('')

  if (!sessionReport) return null

  const { session_id, collection_name, project_path, report, qa_history = [] } = sessionReport
  const avg = report?.average_score ?? 0
  const total = report?.total_questions ?? 0
  const strong = report?.strong_topics ?? []
  const weak = report?.weak_topics ?? []
  const recommendation = report?.recommendation ?? ''
  const learningRecs = report?.learning_recommendations ?? []

  const handleStartPractice = async (topic) => {
    setPracticeTopic(topic)
    setPracticeQ(null)
    setPracticeAnswer('')
    setPracticeEval(null)
    setPracticeError('')
    setPracticeLoading(true)
    try {
      const q = await getVivaQuestion({
        sessionId: session_id,
        collectionName: collection_name,
        focusTopic: topic,
      })
      setPracticeQ(q)
    } catch (err) {
      setPracticeError(err.message || 'Failed to generate practice question.')
    } finally {
      setPracticeLoading(false)
    }
  }

  const handleSubmitPractice = async (e) => {
    e.preventDefault()
    if (!practiceQ || !practiceAnswer.trim()) return
    setPracticeLoading(true)
    setPracticeError('')
    try {
      const res = await evaluateVivaAnswer({
        questionId: practiceQ.question_id,
        sessionId: session_id,
        studentAnswer: practiceAnswer.trim(),
      })
      setPracticeEval(res)
    } catch (err) {
      setPracticeError(err.message || 'Failed to evaluate answer.')
    } finally {
      setPracticeLoading(false)
    }
  }

  return (
    <div className="report-pane">
      <div className="report-topbar">
        <div className="report-tab-active">
          <span>Viva Summary Report</span>
          <button className="report-close-btn" onClick={onClose} title="Close Report">
            <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round">
              <line x1="18" y1="6" x2="6" y2="18" />
              <line x1="6" y1="6" x2="18" y2="18" />
            </svg>
          </button>
        </div>
      </div>

      <div className="report-scroll">
        <div className="report-container">
          <div className="report-header">
            <div>
              <h1 className="report-title">Viva Examination Report</h1>
              <p className="report-meta">
                Project: <span>{project_path}</span> · Session: <code>{session_id}</code>
              </p>
            </div>
            <div className="report-score-badge">
              <span className="score-big">{avg}</span>
              <span className="score-denom">/ 10</span>
            </div>
          </div>

          {/* Stats Grid */}
          <div className="report-stats-grid">
            <div className="report-stat-card">
              <span className="stat-label">Questions Answered</span>
              <span className="stat-value">{total}</span>
            </div>
            <div className="report-stat-card">
              <span className="stat-label">Strong Topics</span>
              <span className="stat-value green">{strong.length}</span>
            </div>
            <div className="report-stat-card">
              <span className="stat-label">Needs Review</span>
              <span className="stat-value red">{weak.length}</span>
            </div>
          </div>

          {/* Recommendation */}
          <div className="report-section">
            <h2 className="report-section-title">Examiner Recommendation</h2>
            <p className="report-recommendation">{recommendation}</p>
          </div>

          {/* Strong & Weak Topics */}
          {(strong.length > 0 || weak.length > 0) && (
            <div className="report-topics-grid">
              <div className="report-section">
                <h2 className="report-section-title">Strong Areas</h2>
                {strong.length === 0 ? (
                  <p className="report-muted">None recorded yet</p>
                ) : (
                  <ul className="topic-list">
                    {strong.map((t, i) => (
                      <li key={i} className="topic-item strong">{t}</li>
                    ))}
                  </ul>
                )}
              </div>
              <div className="report-section">
                <h2 className="report-section-title">Areas to Improve</h2>
                {weak.length === 0 ? (
                  <p className="report-muted">None recorded</p>
                ) : (
                  <ul className="topic-list">
                    {weak.map((t, i) => (
                      <li key={i} className="topic-item weak topic-item-row">
                        <span>{t}</span>
                        <button
                          type="button"
                          className="practice-topic-btn"
                          onClick={() => handleStartPractice(t)}
                          disabled={practiceLoading}
                        >
                          Practice
                        </button>
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            </div>
          )}

          {/* Personalized Learning */}
          {(learningRecs.length > 0 || practiceQ || practiceLoading || practiceError) && (
            <div className="report-section personalized-learning-section">
              <h2 className="report-section-title">Personalized Learning</h2>

              {learningRecs.length > 0 && (
                <ul className="learning-rec-list">
                  {learningRecs.map((rec, idx) => (
                    <li key={idx} className="learning-rec-item">{rec}</li>
                  ))}
                </ul>
              )}

              {practiceLoading && !practiceQ && (
                <p className="report-muted">Generating targeted practice question for {practiceTopic}...</p>
              )}

              {practiceError && <p className="practice-error">{practiceError}</p>}

              {practiceQ && (
                <div className="practice-card">
                  <div className="qa-card-top">
                    <span className="qa-file">
                      Targeted Practice · {practiceQ.chunk?.file_path} ({practiceQ.chunk?.name})
                    </span>
                    <button
                      type="button"
                      className="practice-next-btn"
                      onClick={() => handleStartPractice(practiceTopic)}
                      disabled={practiceLoading}
                    >
                      New Question
                    </button>
                  </div>
                  <p className="qa-question">{practiceQ.question}</p>

                  {!practiceEval ? (
                    <form onSubmit={handleSubmitPractice} className="practice-form">
                      <textarea
                        className="practice-textarea"
                        rows={3}
                        placeholder="Type your answer to practice this weak topic..."
                        value={practiceAnswer}
                        onChange={(e) => setPracticeAnswer(e.target.value)}
                        disabled={practiceLoading}
                      />
                      <button
                        type="submit"
                        className="practice-submit-btn"
                        disabled={practiceLoading || !practiceAnswer.trim()}
                      >
                        {practiceLoading ? 'Evaluating...' : 'Submit Practice Answer'}
                      </button>
                    </form>
                  ) : (
                    <div className="practice-eval">
                      <div className="qa-card-top">
                        <span className={`qa-verdict ${practiceEval.score >= 7 ? 'good' : practiceEval.score >= 4 ? 'mid' : 'low'}`}>
                          {practiceEval.score}/10 · {practiceEval.verdict}
                        </span>
                      </div>
                      <p className="qa-feedback"><strong>Feedback:</strong> {practiceEval.feedback}</p>
                      {practiceEval.ideal_answer && (
                        <p className="qa-ideal"><strong>Ideal Answer:</strong> {practiceEval.ideal_answer}</p>
                      )}
                    </div>
                  )}
                </div>
              )}
            </div>
          )}

          {/* Q&A Breakdown */}
          {qa_history.length > 0 && (
            <div className="report-section">
              <h2 className="report-section-title">Question Breakdown</h2>
              <div className="qa-breakdown-list">
                {qa_history.map((item, idx) => (
                  <div key={idx} className="qa-card">
                    <div className="qa-card-top">
                      <span className="qa-file">{item.file_path} · {item.symbol_name}</span>
                      <span className={`qa-verdict ${item.score >= 7 ? 'good' : item.score >= 4 ? 'mid' : 'low'}`}>
                        {item.score}/10 · {item.verdict}
                      </span>
                    </div>
                    <p className="qa-question">Q{idx + 1}: {item.question}</p>
                    <p className="qa-answer"><strong>Your Answer:</strong> {item.student_answer}</p>
                    <p className="qa-feedback"><strong>Feedback:</strong> {item.feedback}</p>
                    {item.ideal_answer && (
                      <p className="qa-ideal"><strong>Ideal Answer:</strong> {item.ideal_answer}</p>
                    )}
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
