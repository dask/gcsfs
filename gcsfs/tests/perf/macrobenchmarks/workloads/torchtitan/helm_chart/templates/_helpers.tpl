{{- define "torchtitan.validate" -}}
{{- if and .Values.gpu.rdmaClaimTemplate .Values.network.gibVersion -}}
  {{- fail "gpu.rdmaClaimTemplate and network.gibVersion cannot both be set; clear gpu.rdmaClaimTemplate=\"\" for legacy gIB" -}}
{{- end -}}
{{- if and .Values.gpu.rdmaClaimTemplate .Values.network.hostNetwork -}}
  {{- fail "network.hostNetwork=true pods cannot claim the DRA RDMA devices. Set network.hostNetwork=false, or clear gpu.rdmaClaimTemplate=\"\" for legacy gIB" -}}
{{- end -}}
{{- $zoneKey := "topology.kubernetes.io/zone" -}}
{{- if and .Values.zone (hasKey .Values.nodeSelector $zoneKey) -}}
  {{- if ne (toString (index .Values.nodeSelector $zoneKey)) (toString .Values.zone) -}}
    {{- fail (printf "zone=%q conflicts with nodeSelector %s=%q" (toString .Values.zone) $zoneKey (toString (index .Values.nodeSelector $zoneKey))) -}}
  {{- end -}}
{{- end -}}
{{- end -}}

{{- define "torchtitan.masterAddr" -}}
{{- printf "%s-workload-0-0.%s.%s.svc.cluster.local" .Release.Name .Release.Name .Release.Namespace -}}
{{- end -}}
