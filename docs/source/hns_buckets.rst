Hierarchical Namespace (HNS)
==============================================

To train, checkpoint, and serve AI models at peak efficiency, Google Cloud Storage (GCS) offers **Hierarchical Namespace (HNS)**.

``gcsfs`` provides full support for all data and metadata operations on HNS buckets.

What is a Hierarchical Namespace (HNS)?
---------------------------------------

Historically, GCS buckets have utilized a **flat namespace**. In a flat
namespace, directories do not exist as distinct physical entities; they are
simulated by 0-byte objects ending in a slash (``/``) or by filtering object
prefixes during list operations.

A `Hierarchical Namespace (HNS) <https://cloud.google.com/storage/docs/hns-overview>`_ introduces true, logical directories as first-class resources to GCS.

Under the Hood: The ``ExtendedFileSystem``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``gcsfs`` utilizes the ``ExtendedFileSystem`` class under the hood (implemented in `gcsfs/extended_gcsfs.py <https://github.com/fsspec/gcsfs/blob/main/gcsfs/extended_gcsfs.py>`_).

Importantly, ``ExtendedFileSystem`` is designed to be fully backward-compatible. Before executing directory operations, it automatically identifies the underlying bucket type. If it detects a standard flat-namespace bucket, it routes the request back to standard object-level operations, ensuring your existing buckets continue to work without issue.

The fundamental architectural shift is that ``ExtendedFileSystem`` actively routes directory-level operations to the **GCS Folders grpc API** instead of relying solely on the Objects API.

.. list-table:: **Operation Semantics: Flat Namespace vs. HNS**
   :widths: 15 40 45
   :header-rows: 1

   * - Operation
     - Flat Namespace (Standard ``gcsfs``)
     - HNS Namespace (``ExtendedFileSystem``)
   * - **``mkdir``**
     - Only used for creating buckets, since GCS Flat namespace doesn't have real directories.
     - Calls the native GCS Folders API, creating physical GCS Folder resource instead of simulating with 0 byte object or object prefix.
   * - **``rmdir``**
     - Primarily used to delete buckets, as directories do not exist as distinct physical entities.
     - Used to delete empty folders natively via the GCS Folders API, in addition to deleting buckets.
   * - **``rm``**
     - Paginates through and individually issues delete requests for every object matching the prefix.
     - Deletes the folder resource and its contents via different delete requests corresponding to folder or file.
   * - **``rename`` / ``mv``**
     - Issues a ``Copy`` request for each object under the prefix, followed by ``Delete``. Non-atomic, ``O(N)``.
     - Triggers a single native metadata-only rename on the folder. **Atomic** and more performant, ``O(1)``, helpful in Checkpointing.
   * - **``info``**
     - Infers directory existence by checking for child objects, returning mocked 0-byte metadata.
     - Uses ``get_folder_metadata`` to explicitly query the Folders API, returning accurate metadata (creation time, resource IDs).

Important Differences to Keep in Mind
-------------------------------------

While ``gcsfs`` aims to abstract the differences via the ``fsspec`` API, you should be aware of standard HNS limitations imposed by the Google Cloud Storage API:

1. **Implicit directories:** In standard GCS, you can create an object ``a/b/c.txt`` without the directories ``a/`` or ``a/b/`` physically existing. In HNS, the parent folder resources must exist (or be created) before the object can be written. ``gcsfs`` handles parent folder creation natively under the hood.
2. **``mkdir`` behavior:** Previously, in a flat namespace, calling ``mkdir`` on a path could only ensure the underlying bucket exists. With HNS enabled, calling ``mkdir`` will create an actual folder resource in GCS. Furthermore, if you want to create nested folders (eg: bucket/a/b/c/d), pass ``create_parents=True``, it will physically create all intermediate folder resources along the specified path.
3. **No mixing or toggling:** You cannot toggle HNS on an existing flat-namespace bucket. You must create a new HNS bucket and migrate your data.
4. **Object naming:** Object names in HNS cannot end with a slash (``/``) unless without the creation of physical folder resources.
5. **Non-Recursive Wildcard Deletions:** When using wildcard deletions without recursion (e.g., ``gcs.rm("bucket/dir/*", recursive=False)``), if the pattern matches a non-empty directory, HNS buckets will raise an error (typically surfaced as an ``OSError`` due to a failed precondition). In contrast, standard flat-namespace buckets silently ignore non-empty directories under the same circumstances.
6. **Objects and folders with the same name:** For a same-bucket move, use a trailing slash on the source (for example, ``gcs.mv("bucket/run/a/", "bucket/run/z")``) to select an existing folder when an object shares its name. Without the trailing slash, the directory cache can affect which entry a move selects. The directory cache can also affect how non-recursive removal resolves a shared name.

Rename Operation Benchmarks
---------------------------

The following benchmarks show the time taken (in seconds) to rename a directory containing a large number of files (spread across 256 folders and 8 levels) in a standard Regional bucket versus an HNS bucket (can be replicated using `gcsfs/tests/perf/microbenchmarks/rename`):

.. list-table::
   :header-rows: 1

   * - File Count
     - Standard Regional (seconds)
     - HNS (seconds)
   * - 65K Files
     - 75.69
     - 15.4
   * - 100K Files
     - 170.6
     - 23.2

For more details on managing these buckets, refer to the official documentation for `Hierarchical Namespace <https://cloud.google.com/storage/docs/hns-overview>`_.

.. _bucket-type-detection-and-caching:

Bucket Type Detection and Caching
---------------------------------

Before routing directory-level or file-level operations, the ``ExtendedGcsFileSystem`` performs a bucket type detection query via the Cloud Storage Control API's ``get_storage_layout`` method to determine if the bucket is HNS-enabled or Zonal.

* **Success Caching:** Once the bucket type is successfully determined, the filesystem caches this layout type to avoid repeated API lookup overhead for subsequent operations.
* **Fallback Behavior:** The filesystem uses standard flat-namespace operations (``UNKNOWN``) in the cases below. Fallbacks after a failed lookup are stored separately from real answers for 5 minutes:

  * The endpoint is plain ``http://`` (for example an emulator such as fake-gcs-server). The lookup always uses TLS, so it is not attempted, and nothing is stored.
  * The endpoint is not the default ``https://storage.googleapis.com`` (or ``https://storage.<universe>``) and has not yet answered a lookup on this filesystem instance, and a single attempt fails with any error other than ``NotFound``. Such endpoints, e.g. regional endpoints, may not serve the Storage Control API. Once a lookup succeeds on a non-default endpoint (such as Private Service Connect, or ``https://storage.mtls.googleapis.com`` passed as ``endpoint_url``), this instance treats it like the default endpoint.
  * The lookup returns ``PermissionDenied`` (the caller needs ``storage.objects.list`` on the bucket), ``Unauthenticated`` for an anonymous caller, ``InvalidArgument``, ``FailedPrecondition``, or ``MethodNotImplemented``. For an anonymous caller, ``Unauthenticated`` means a missing permission; a caller with credentials that a Storage Control endpoint rejects gets the error instead, except in the client certificate case below.
  * The caller uses a client certificate (mutual TLS) and no lookup has succeeded on this instance yet, and the lookup returns ``Unauthenticated``. The HTTP requests present the certificate (by default to ``storage.mtls.googleapis.com``), but the gRPC lookup goes to the regular endpoint without it, where certificate-bound tokens are rejected.

  Fallbacks are re-checked automatically after 5 minutes, or immediately after calling ``invalidate_storage_layout_cache()``. A bucket that does not exist is looked up again on the next operation.
* **Lookup Failures:** On the default endpoint (and any non-default endpoint that has answered a lookup on this instance), any other lookup error — transient failures after retries (such as during a Storage Control outage), rejected credentials, or unexpected statuses such as ``Cancelled`` or ``Aborted`` — raises instead of falling back. Falling back would silently change the result of HNS operations: ``mv`` of a folder would move nothing, and ``makedirs`` would create no folder. Because the layout is looked up before an operation is routed, this applies to the first operation on any bucket whose layout is not cached yet, standard buckets included. The directory listing cache update after ``mv_file`` and ``rm_file`` uses only a cached real layout and never waits for a lookup.

Waiting for Folder Renames
--------------------------

A folder rename runs as a long-running operation on the server. ``ExtendedGcsFileSystem`` checks its status every 0.2 s at first, then waits about 20% of the elapsed time between checks (at most 30 s, with random jitter), and backs off when status checks keep failing with transient errors. If the rename has not finished after 300 s, ``mv`` raises ``TimeoutError``; the rename may still complete on the server, so check the destination before retrying. To change the limit, pass ``poll_timeout`` to ``mv`` in seconds, or ``None`` for no limit.

.. code-block:: python

    import fsspec

    fs = fsspec.filesystem("gcs")

    # Wait up to 10 minutes
    fs.mv("my-bucket/src_dir", "my-bucket/dst_dir", poll_timeout=600)

    # No limit
    fs.mv("my-bucket/src_dir", "my-bucket/dst_dir", poll_timeout=None)

To wait with ``google-api-core``'s ``operation.result()`` instead, pass ``fast_lro_polling=False``, or set it through the ``fsspec`` configuration. In this mode ``mv`` has no time limit, status checks follow ``google-api-core``'s retry rules, and cancelling ``mv`` does not cancel the rename on the server. ``poll_timeout`` has no effect in this mode.

.. code-block:: python

    import fsspec

    # For one filesystem
    fs = fsspec.filesystem("gcs", fast_lro_polling=False)

    # For every gcs filesystem created after this
    fsspec.config.conf.setdefault("gcs", {})["fast_lro_polling"] = False

Or with an environment variable:

.. code-block:: bash

    export FSSPEC_GCS_FAST_LRO_POLLING=false

``fsspec`` parses the environment variable as JSON, so use ``true`` or ``false``. Other spellings such as ``False`` or ``no`` arrive as strings and leave fast polling on.

Disabling HNS Support
------------------------------

You can disable these features by explicitly setting an environment variable of the same name.

**Code Example**

.. code-block:: bash

    export GCSFS_EXPERIMENTAL_ZB_HNS_SUPPORT=false

**Note:** *The choice of which filesystem class to use is made at import time based on the GCSFS_EXPERIMENTAL_ZB_HNS_SUPPORT environment variable, and cannot be controlled via constructor arguments passed to GCSFileSystem (but you can still import each class explicitly, if needed).*
