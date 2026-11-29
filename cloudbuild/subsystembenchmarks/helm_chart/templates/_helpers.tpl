{{- define "ssb.validate" -}}
{{- $acc := toString .Values.accelerator -}}
{{- if not (has $acc (list "gpu" "tpu")) -}}
  {{- fail (printf "accelerator must be 'gpu' or 'tpu', got %q" $acc) -}}
{{- end -}}
{{- $nodes := int .Values.nodes -}}
{{- if lt $nodes 1 -}}
  {{- fail (printf "nodes must be >= 1, got %d" $nodes) -}}
{{- end -}}
{{- if lt (int .Values.activeDeadlineSeconds) 1 -}}
  {{- fail (printf "activeDeadlineSeconds must be >= 1, got %v" .Values.activeDeadlineSeconds) -}}
{{- end -}}
{{- if eq $acc "tpu" -}}
  {{- if gt (len .Release.Name) 20 -}}
    {{- fail (printf "TPU JobSet release name must be <= 20 characters (got %d: %q)" (len .Release.Name) .Release.Name) -}}
  {{- end -}}
  {{- if not .Values.tpu.serviceAccount -}}
    {{- fail "tpu.serviceAccount must be set when accelerator=tpu" -}}
  {{- end -}}
  {{- $prio := toString .Values.tpu.priority -}}
  {{- if not (has $prio (list "medium" "low" "very-low")) -}}
    {{- fail (printf "tpu.priority must be one of medium, low, very-low (got %q)" $prio) -}}
  {{- end -}}
  {{- $duration := int .Values.tpu.durationMinutes -}}
  {{- if or (lt $duration 1) (gt $duration 180) -}}
    {{- fail (printf "tpu.durationMinutes must be in [1, 180] (the TPU queue limit), got %v" .Values.tpu.durationMinutes) -}}
  {{- end -}}
  {{- if not (index .Values.tpu.topology (toString $nodes)) -}}
    {{- fail (printf "no tpu.topology entry configured for nodes=%d" $nodes) -}}
  {{- end -}}
{{- end -}}
{{- end -}}

{{- define "ssb.image" -}}
{{- if eq (toString .Values.accelerator) "tpu" -}}
  {{- .Values.image.tpu -}}
{{- else -}}
  {{- .Values.image.gpu -}}
{{- end -}}
{{- end -}}

{{- define "ssb.tpuTopology" -}}
{{- index .Values.tpu.topology (toString (int .Values.nodes)) -}}
{{- end -}}

{{- define "ssb.buildId" -}}
{{- .Values.buildId | default .Values.runId -}}
{{- end -}}

{{- define "ssb.shouldPinZone" -}}
{{- $bt := toString .Values.bucketType -}}
{{- if or (eq $bt "zonal") (hasPrefix "rapid_cache_" $bt) (contains "_rcu_" $bt) -}}
true
{{- end -}}
{{- end -}}

{{- define "ssb.leaderAddr" -}}
{{- printf "%s-workload-0-0.%s.%s.svc.cluster.local" .Release.Name .Release.Name .Release.Namespace -}}
{{- end -}}
