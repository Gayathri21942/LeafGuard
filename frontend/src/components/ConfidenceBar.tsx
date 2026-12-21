interface Props {
  rank: number
  label: string
  confidence: number
  displayName: string
}

export default function ConfidenceBar({ rank, label, confidence, displayName }: Props) {
  const pct = Math.round(confidence * 100)
  const color =
    rank === 1
      ? 'bg-leaf-500'
      : rank === 2
        ? 'bg-leaf-300'
        : 'bg-leaf-200'

  return (
    <div>
      <div className="flex justify-between text-sm mb-1">
        <span className="font-medium text-gray-800">
          #{rank} {displayName}
        </span>
        <span className="text-gray-500">{pct}%</span>
      </div>
      <div className="h-3 rounded-full bg-gray-200 overflow-hidden">
        <div
          className={`h-full rounded-full ${color} transition-all duration-500`}
          style={{ width: `${pct}%` }}
        />
      </div>
      <p className="text-xs text-gray-400 mt-0.5 font-mono truncate" title={label}>
        {label}
      </p>
    </div>
  )
}
