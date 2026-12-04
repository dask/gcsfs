{{- define "torchtitan.validate" -}}
{{- if and .Values.gpu.rdmaClaimTemplate .Values.network.gibVersion -}}
  {{- fail "gpu.rdmaClaimTemplate and network.gibVersion cannot both be set; clear gpu.rdmaClaimTemplate=\"\" for legacy gIB" -}}
{{- end -}}
{{- end -}}

{{- define "torchtitan.masterAddr" -}}
{{- printf "%s-workload-0-0.%s.%s.svc.cluster.local" .Release.Name .Release.Name .Release.Namespace -}}
{{- end -}}
